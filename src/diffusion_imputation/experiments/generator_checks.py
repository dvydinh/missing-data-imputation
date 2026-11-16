"""Train-only wiring test and hardware measurements. No study weights leave these probes."""

import copy
import time

import numpy as np
import torch

from ..common import write_json
from ..data.masks import benchmark_masks, online_masks
from ..models.baselines import classical_samples
from ..training.components import atomic_checkpoint, construct
from ..training.updates import generate, train_step


def wiring(train, config, device, directory):
    path = directory / "wiring.json"
    torch.manual_seed(config["seed"])
    indices = np.random.default_rng(config["seed"]).choice(len(train), size=64, replace=False)
    truth = train[indices]
    fixed = benchmark_masks((1, *truth.shape[1:]), "blackout", 0.5, config["mask_seed"])
    mask = np.repeat(fixed, len(truth), axis=0)
    x = torch.as_tensor(truth, device=device)
    m = torch.as_tensor(mask, device=device)
    model = construct("diffusion", x.shape[1:], dict(config, sample_fp32=True)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["peak_lr"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["wiring_updates"])

    @torch.no_grad()
    def probe():
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(config["seed"] + 100)
            return float(model.loss(x, m))

    initial = probe()
    resume = directory / "wiring_last.pt"
    start = 0
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise RuntimeError("Use the original wiring microbatch to resume this check.")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, initial = state["step"], state["initial"]
        torch.cuda.set_rng_state(state["cuda_rng"])
        print(f"Resuming wiring after update {start}.")
    for step in range(start + 1, config["wiring_updates"] + 1):
        train_step(model, optimizer, x, m, config["microbatch"])
        scheduler.step()
        if step % 250 == 0:
            print(f"Wiring {step}: fixed-probe loss {probe():.6f}  target < {initial * 0.01:.6f}", flush=True)
        if step % 500 == 0:
            atomic_checkpoint(
                resume,
                {
                    "config": config,
                    "weights": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "step": step,
                    "initial": initial,
                    "cuda_rng": torch.cuda.get_rng_state(),
                },
            )
    final = probe()
    samples = generate(model, truth, mask, config["gate_draws"], 1, device, config["seed"] + 200)
    interpolation = classical_samples("interpolation", train, truth * mask, mask)

    def mse(prediction):
        return float(np.square(prediction.mean(1) - truth)[mask == 0].mean())

    error, reference = mse(samples), mse(interpolation)
    report = {
        "updates": config["wiring_updates"],
        "train_indices": indices.tolist(),
        "pattern": "one shared blackout-50 mask",
        "initial_loss": initial,
        "final_loss": final,
        "loss_ratio": final / initial,
        "ensemble_mean_mse": error,
        "interpolation_mse": reference,
        "draws": config["gate_draws"],
        "passed": final < initial * 0.01 and error < reference,
    }
    write_json(path, report)
    print(f"Wiring loss ratio {final / initial:.5f}, MSE {error:.6f}, interpolation {reference:.6f}.")
    return report


def _probe_batch(train, config, device, batch):
    torch.manual_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    model = construct("diffusion", train.shape[1:], config).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["peak_lr"])
    x = torch.as_tensor(train[:64], device=device)
    for step in range(13):
        if step == 3:
            torch.cuda.synchronize()
            start = time.perf_counter()
        train_step(model, optimizer, x, online_masks(x), batch, ema, config["ema_decay"])
    torch.cuda.synchronize()
    return 10 / (time.perf_counter() - start), torch.cuda.max_memory_allocated()


def _available(config, device):
    free, total = torch.cuda.mem_get_info(device)
    return (free + torch.cuda.memory_reserved(device)) / config["memory_margin"], total


def training_capacity(train, config, device):
    for microbatch in (64, 32, 16, 8, 4, 2, 1):
        torch.cuda.empty_cache()
        limit, _ = _available(config, device)
        try:
            rate, peak = _probe_batch(train, config, device, microbatch)
            if peak <= limit:
                return {"microbatch": microbatch, "updates_per_second": rate, "peak_bytes": peak}
        except torch.OutOfMemoryError:
            pass
    raise RuntimeError("No training microbatch fits with the required memory margin.")


def throughput(train, config, device):
    probes = []
    for width in (192, 128):
        candidate = dict(config, width=width, sample_fp32=True)
        details = training_capacity(train, candidate, device)
        budget = min(40000, int(details["updates_per_second"] * 4500))
        probes.append({"width": width, **details, "proposed_updates": budget})
        if budget >= 20000:
            break
    torch.cuda.empty_cache()
    limit, total = _available(config, device)
    # Probe the widest rung so the common generation batch also fits the original reference.
    model = construct("diffusion", train.shape[1:], dict(candidate, width=192)).to(device).eval()
    generation = []
    for batch in (1, 2, 4, 8, 16, 32, 64, 128):
        if batch > config["max_generation_batch"]:
            break
        torch.cuda.reset_peak_memory_stats()
        try:
            x = torch.as_tensor(train[:batch], device=device)
            m = online_masks(x, 0)
            torch.cuda.synchronize()
            start = time.perf_counter()
            output = model.sample(x * m, m, config["gate_draws"])
            torch.cuda.synchronize()
            rate = batch / (time.perf_counter() - start)
            peak = torch.cuda.max_memory_allocated()
            del output
            if peak > limit:
                break
            generation.append({"batch": batch, "records_per_second": rate, "peak_bytes": peak})
            print(f"FP32 generation, batch {batch}: {rate:.2f} records/s, peak {peak / 1e9:.2f} GB.")
        except torch.OutOfMemoryError:
            break
    if not generation:
        raise RuntimeError("Even one 19-draw record exceeds the generation memory budget.")
    fastest = max(generation, key=lambda item: item["records_per_second"])
    peak = max(probes[0]["peak_bytes"], details["peak_bytes"], fastest["peak_bytes"])
    return {
        "gpu": torch.cuda.get_device_name(device),
        "total_gb": total / 1e9,
        "training": probes,
        "sampling": generation,
        "width": width,
        "microbatch": details["microbatch"],
        "generation_batch": fastest["batch"],
        "draws": config["gate_draws"],
        "recommended_min_vram_gb": peak * config["memory_margin"] / 1e9,
        "final_updates": budget,
    }
