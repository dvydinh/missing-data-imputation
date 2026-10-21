"""Update-count training and resumable validation checkpoints for the generator study."""

import copy
import math
import time

import numpy as np
import torch

from ..common import write_json
from ..data.masks import mask_library, online_masks
from ..models.diffusion import fit_anchor_scale
from .components import atomic_checkpoint, construct, training_masks


def learning_rate(step, config):
    warmup = config["warmup_updates"]
    if step <= warmup:
        return config["peak_lr"] * step / warmup
    progress = (step - warmup) / (config["updates"] - warmup)
    weight = (1 + math.cos(math.pi * progress)) / 2
    return config["final_lr"] + (config["peak_lr"] - config["final_lr"]) * weight


def templates(shape, config, device):
    channels, length = shape
    library = []
    for i, pattern in enumerate(config["training_patterns"]):
        for j, rate in enumerate(config["training_rates"]):
            count = config["training_masks_per_case"]
            if pattern == "blackout":
                count = min(count, length - round(length * rate) + 1)
            if pattern == "channel":
                hidden = min(channels - 1, max(1, round(channels * rate)))
                count = min(count, math.comb(channels, hidden))
            seed = config["training_mask_seed"] + 100 * i + j
            library.append(mask_library(channels, length, count, rate, pattern, seed))
    return torch.as_tensor(np.unique(np.concatenate(library), axis=0), device=device)


def train_step(model, optimizer, x, mask, microbatch, averaged=None, decay=0.999):
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=x.device)
    count = (1 - mask).sum().clamp_min(1)
    for batch, m in zip(x.split(microbatch), mask.split(microbatch)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
            loss = model.loss(batch, m) * ((1 - m).sum() / count)
        loss.backward()
        total += loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if averaged is not None:
        with torch.no_grad():
            for target, source in zip(averaged.parameters(), model.parameters()):
                target.lerp_(source, 1 - decay)
    return total


@torch.no_grad()
def generate(model, truth, mask, draws, batch, device, seed):
    results = []
    model.eval()
    fp32 = model.config.get("sample_fp32", False) if hasattr(model, "config") else True
    mixed = not fp32 and torch.cuda.is_bf16_supported()
    with torch.random.fork_rng(devices=[0]), torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
        torch.manual_seed(seed)
        for start in range(0, len(truth), batch):
            m = torch.as_tensor(mask[start : start + batch], device=device)
            y = torch.as_tensor(truth[start : start + batch], device=device) * m
            samples = model.sample(y, m, draws)
            preserved = torch.equal(samples * m[:, None], y[:, None].expand_as(samples))
            if not torch.isfinite(samples).all() or not preserved:
                raise ValueError("Sampler produced non-finite values or changed visible entries")
            results.append(samples.float().cpu().numpy())
    return np.concatenate(results)


def fit_updates(train, config, directory, device, validate, name="diffusion"):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "last.pt"
    best_path = directory / "selected.pt"
    torch.manual_seed(config["seed"])
    shape = train.shape[1:]
    model = construct(name, shape, config).to(device)
    old_budget = config["epoch_budget"]
    library = templates(shape, config, device) if config["mask_source"] == "library" else None

    def draw(x):
        p = config["unconditional_probability"]
        return online_masks(x, p) if library is None else training_masks(x, library, p)

    state = torch.load(path, map_location="cpu", weights_only=True) if path.is_file() else None
    if state is not None and (state["config"] != config or state["model"] != name):
        raise ValueError(f"Checkpoint lineage mismatch in {directory}")
    if config["anchored"] and name == "diffusion" and state is None:
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(config["seed"] + 1001)
            scale, counts = fit_anchor_scale(train, device, config["batch_size"], draw)
        model.anchor_scale.copy_(scale)
        write_json(directory / "anchor.json", {"rms": scale.tolist(), "counts": counts.tolist()})
    averaged = None if old_budget else copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    batch = config["effective_batch_size"] if old_budget else config["batch_size"]
    steps = math.ceil(len(train) / batch)
    limit = config["epochs"] * steps if old_budget else config["updates"]
    start, best, history, selected = 0, math.inf, [], None
    if state:
        model.load_state_dict(state["weights"])
        if averaged is not None:
            averaged.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, history, selected = (state[key] for key in ("step", "best", "history", "selected"))
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        print(f"Resuming {directory.name} after update {start}.", flush=True)
    started = time.monotonic()
    order = None
    records = torch.Generator()
    for step in range(start + 1, limit + 1):
        if old_budget:
            epoch, position = divmod(step - 1, steps)
            if position == 0 or order is None:
                order = np.random.default_rng(config["seed"] + epoch).permutation(len(train))
            indices = order[position * batch : (position + 1) * batch]
        else:
            records.manual_seed(config["seed"] + step)
            indices = torch.randint(len(train), (batch,), generator=records).numpy()
            optimizer.param_groups[0]["lr"] = learning_rate(step, config)
        x = torch.as_tensor(train[indices], device=device)
        model.train()
        # Pair data and mask streams across regression and diffusion, independently of noise draws.
        torch.cuda.manual_seed(config["seed"] + 10_000_000 + step)
        mask = draw(x)
        torch.cuda.manual_seed(config["seed"] + 20_000_000 + step)
        loss = train_step(model, optimizer, x, mask, config["microbatch"], averaged, config["ema_decay"])
        interval = 10 * steps if old_budget else config["checkpoint_interval"]
        if step % 250 == 0 or step == 1:
            pace = (step - start) / (time.monotonic() - started)
            print(f"{directory.name} {step}/{limit} loss {loss.item():.6f}  {pace:.2f} updates/s", flush=True)
        if step % interval and step != limit:
            continue
        estimator = model if averaged is None else averaged
        metrics = validate(estimator, step)
        score = float(np.mean(list(metrics.values())))
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite validation score")
        history.append({"step": step, "fair_crps": metrics, "score": score})
        if score < best:
            best = score
            selected = {
                "weights": {
                    key: value.detach().cpu().clone() for key, value in estimator.state_dict().items()
                },
                "config": config,
                "model": name,
                "step": step,
                "score": score,
            }
        atomic_checkpoint(
            path,
            {
                "config": config,
                "model": name,
                "step": step,
                "history": history,
                "best": best,
                "weights": model.state_dict(),
                "ema": None if averaged is None else averaged.state_dict(),
                "optimizer": optimizer.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
                "selected": selected,
            },
        )
        write_json(directory / "history.json", history)
    write_json(directory / "history.json", history)
    atomic_checkpoint(best_path, selected)
    return best_path
