from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ..common import compatible_source, cuda_device, source_hash, write_json
from ..training.components import atomic_checkpoint, construct, training_masks


def choose_microbatch(model, train, library, config, device):
    if not config["autotune_batch"]:
        return min(config["batch_size"], len(train)), []
    candidates = sorted(
        set(min(n, len(train), config["effective_batch_size"]) for n in config["batch_candidates"])
    )
    measurements, selected = [], None
    for size in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            x = torch.as_tensor(train[:size], device=device)
            mask = training_masks(x, library, config["unconditional_probability"])
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                loss = model.loss(x, mask)
            loss.backward()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated()
            model.zero_grad(set_to_none=True)
            measurements.append({"batch_size": size, "peak_bytes": peak, "seconds": seconds})
            budget = torch.cuda.get_device_properties(device).total_memory * config["memory_fraction"]
            if peak * 1.3 < budget:
                if selected is None or size / seconds > selected[1]:
                    selected = (size, size / seconds)
            del loss, x, mask
        except torch.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            break
    if selected is None:
        raise RuntimeError("No microbatch fits the declared memory budget.")
    return selected[0], measurements


def fit(
    name: str,
    arrays: dict,
    library: np.ndarray,
    config: dict,
    run: Path,
    cohort_hash: str,
    resume: Path | None = None,
):
    device = cuda_device(config["min_vram_gb"])
    seed = config["seed"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = construct(name, arrays["train"].shape[1:], config).to(device)
    mask_tensor = torch.as_tensor(library, device=device)
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume is not None else None
    if state is None:
        size, timings = choose_microbatch(model, arrays["train"], mask_tensor, config, device)
    else:
        size, timings = state["microbatch"], []
    write_json(
        run / f"{name}_hardware.json",
        {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "microbatch": size,
            "autotune": timings,
            "effective_batch_target": config["effective_batch_size"],
            "precision": "bfloat16" if torch.cuda.is_bf16_supported() else "float32",
        },
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=1e-4)
    best, start, bad = float("inf"), 0, 0
    if state is not None:
        if (
            state["cohort_hash"] != cohort_hash
            or state["model"] != name
            or state["config"] != config
            or not compatible_source(state["source_sha256"], "resume", source_hash())
        ):
            raise ValueError("Resume checkpoint identity mismatch")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, bad = state["epoch"] + 1, state["best"], state["bad"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        atomic_checkpoint(run / f"{name}_best.pt", state["best_checkpoint"])
        atomic_checkpoint(run / f"{name}_last.pt", state)
        best_checkpoint = state["best_checkpoint"]
    else:
        best_checkpoint = None
    accumulation = max(1, config["effective_batch_size"] // size)
    training = TensorDataset(torch.from_numpy(arrays["train"]))
    validation = TensorDataset(torch.from_numpy(arrays["validation"]))
    started = time.perf_counter()
    for epoch in range(start, config["epochs"]):
        if bad >= config["patience"]:
            break
        generator = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(
            training,
            batch_size=size,
            shuffle=True,
            generator=generator,
            pin_memory=True,
            num_workers=config["num_workers"],
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, count = 0.0, 0
        for batch_index, (cpu,) in enumerate(loader):
            x = cpu.to(device, non_blocking=True)
            mask = training_masks(x, mask_tensor, config["unconditional_probability"])
            group_start = (batch_index // accumulation) * accumulation
            group_size = min(accumulation, len(loader) - group_start)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                loss = model.loss(x, mask)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {name} training loss")
            (loss / group_size).backward()
            if (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total += float(loss.detach()) * len(x)
            count += len(x)
        model.eval()
        validation_sum, validation_count = 0.0, 0
        with torch.random.fork_rng(devices=[0]), torch.no_grad():
            torch.manual_seed(seed + 100000)
            torch.cuda.manual_seed_all(seed + 100000)
            for (cpu,) in DataLoader(validation, batch_size=size, shuffle=False):
                x = cpu.to(device)
                mask = training_masks(x, mask_tensor, config["unconditional_probability"])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                    value = model.loss(x, mask)
                validation_sum += float(value) * len(x)
                validation_count += len(x)
        validation_loss = validation_sum / validation_count
        if not np.isfinite(validation_loss):
            raise FloatingPointError("Non-finite validation loss")
        improved = validation_loss < best
        best, bad = (validation_loss, 0) if improved else (best, bad + 1)
        state = {
            "model": name,
            "weights": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "shape": list(arrays["train"].shape[1:]),
            "cohort_hash": cohort_hash,
            "epoch": epoch,
            "best": best,
            "bad": bad,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "microbatch": size,
        }
        state["source_sha256"] = source_hash()
        if improved:
            best_checkpoint = {
                key: state[key] for key in ("model", "config", "shape", "cohort_hash", "epoch")
            }
            best_checkpoint["weights"] = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        state["best_checkpoint"] = best_checkpoint
        atomic_checkpoint(run / f"{name}_last.pt", state)
        if improved:
            atomic_checkpoint(run / f"{name}_best.pt", best_checkpoint)
        row = {
            "epoch": epoch + 1,
            "training_loss": total / count,
            "validation_loss": validation_loss,
            "elapsed_seconds": time.perf_counter() - started,
        }
        with (run / f"{name}_training.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        if (epoch + 1) % config["log_every"] == 0 or epoch == start:
            print(f"{name}: epoch {epoch + 1}, validation loss {validation_loss:.6f}", flush=True)
    return load_model(run / f"{name}_best.pt", device, cohort_hash)


def load_model(path: Path, device, cohort_hash: str):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["cohort_hash"] != cohort_hash:
        raise ValueError("Model and cohort fingerprints differ")
    model = construct(state["model"], state["shape"], state["config"]).to(device)
    model.load_state_dict(state["weights"])
    return model.eval()


def sampler(model, device, batch_size: int):
    def sample(observed, mask, draws):
        outputs = []
        with (
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()),
        ):
            for begin in range(0, len(observed), batch_size):
                x = torch.as_tensor(observed[begin : begin + batch_size], device=device)
                m = torch.as_tensor(mask[begin : begin + batch_size], device=device)
                values = model.sample(x, m, draws).float().cpu().numpy()
                outputs.append(values)
        return np.concatenate(outputs)

    return sample
