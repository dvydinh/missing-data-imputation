from __future__ import annotations

import numpy as np


def mask_library(channels: int, length: int, count: int, rate: float, pattern: str, seed: int):
    rng = np.random.default_rng(seed)
    masks = np.ones((count, channels, length), dtype=np.float32)
    index, attempts, seen = 0, 0, set()
    while index < count:
        attempts += 1
        if attempts > 1000 * count:
            raise ValueError("Cannot construct enough distinct masks for this geometry")
        masks[index] = 1
        if pattern == "entry":
            hidden = rng.choice(channels * length, max(1, round(rate * channels * length)), replace=False)
            masks[index].reshape(-1)[hidden] = 0
        elif pattern == "block":
            width = min(length, max(1, round(rate * length)))
            for channel in range(channels):
                start = int(rng.integers(length - width + 1))
                masks[index, channel, start : start + width] = 0
        elif pattern == "blackout":
            width = min(length, max(1, round(rate * length)))
            start = int(rng.integers(length - width + 1))
            masks[index, :, start : start + width] = 0
        elif pattern == "channel":
            hidden = rng.choice(channels, min(channels - 1, max(1, round(rate * channels))), replace=False)
            masks[index, hidden] = 0
        else:
            raise ValueError(f"Unknown mask pattern: {pattern}")
        key = masks[index].tobytes()
        if key not in seen:
            seen.add(key)
            index += 1
    if np.any(masks.reshape(count, -1).sum(1) == 0):
        raise ValueError("A mask hides every coordinate; reduce the missing rate.")
    if len(np.unique(masks.reshape(count, -1), axis=0)) != count:
        raise ValueError("Duplicate mask templates; reduce mask_count or change the seed.")
    return masks


def mechanism_probabilities(x: np.ndarray, count: int, mechanism: str, strength: float = 0.8):
    if not 0 <= strength < 1:
        raise ValueError("Mechanism strength must be in [0, 1).")
    if mechanism == "mcar":
        return np.full((len(x), count), 1 / count)
    if mechanism not in {"mnar_positive", "mnar_negative", "mar_driver"}:
        raise ValueError("Unsupported simulation mechanism")
    flat = x.reshape(len(x), -1)
    if mechanism == "mar_driver":
        contrast = np.tanh(flat[:, 0])
    else:
        contrast = np.tanh(flat[:, ::2].mean(1)) * np.tanh(flat[:, 1::2].mean(1))
    direction = np.linspace(-1, 1, count)
    sign = -1 if mechanism == "mnar_negative" else 1
    return (1 + sign * strength * contrast[:, None] * direction[None]) / count


def observe(
    x: np.ndarray,
    masks: np.ndarray,
    mechanism: str,
    seed: int,
    strength: float = 0.8,
    partition=None,
    *,
    return_probabilities=False,
):
    if mechanism == "mar_driver" and not masks[:, 0, 0].all():
        raise ValueError("The MAR driver must be observed under every mask")
    if mechanism in {"cell_mnar_positive", "cell_mnar_negative"}:
        if partition is None:
            raise ValueError("Cell-based simulation requires the prespecified partition")
        cells = partition.predict(x)
        sign = 1 if mechanism == "cell_mnar_positive" else -1
        contrast = 2 * (cells % 2) - 1
        direction = np.linspace(-1, 1, len(masks))
        probabilities = (1 + sign * strength * contrast[:, None] * direction[None]) / len(masks)
    else:
        probabilities = mechanism_probabilities(x, len(masks), mechanism, strength)
    rng = np.random.default_rng(seed)
    identifiers = (rng.random(len(x))[:, None] > probabilities.cumsum(1)).sum(1)
    identifiers = np.minimum(identifiers, len(masks) - 1)
    observed = np.where(masks[identifiers].astype(bool), x, 0).astype(np.float32)
    identifiers = identifiers.astype(np.int64)
    if return_probabilities:
        return observed, identifiers, probabilities
    return observed, identifiers


def benchmark_masks(shape, pattern, rate, seed):
    """Draw independently for each record. Repeated starts are valid, especially for blackouts."""
    n, channels, length = shape
    if not 0 < rate < 1 or min(n, channels, length) < 1:
        raise ValueError("Invalid benchmark dimensions or rate")
    rng = np.random.default_rng(seed)
    if pattern == "entry":
        visible = rng.random(shape) >= rate
    elif pattern in {"block", "blackout"}:
        width = min(length - 1, max(1, round(length * rate)))
        starts = rng.integers(length - width + 1, size=(n, channels if pattern == "block" else 1, 1))
        offset = np.arange(length) - starts
        visible = np.broadcast_to((offset < 0) | (offset >= width), shape)
    else:
        raise ValueError(f"Unsupported benchmark pattern: {pattern}")
    count = visible.sum((1, 2))
    if (count == 0).any() or (count == channels * length).any():
        raise ValueError("Each benchmark record must have both observed and hidden entries")
    return visible.astype(np.float32)


def online_masks(x, unconditional=0.15):
    """The shape and device are the only properties read from x."""
    import torch

    batch, channels, length = x.shape
    device = x.device
    shape = (batch, 1, 1)
    pattern = torch.randint(4, shape, device=device)
    rate = 0.05 + 0.9 * torch.rand(shape, device=device)
    width = (rate * length).round().clamp(1, length - 1)
    starts = (torch.rand(batch, channels, 1, device=device) * (length - width + 1)).floor()
    offset = torch.arange(length, device=device) - torch.where(pattern == 2, starts[:, :1], starts)
    hidden = (offset >= 0) & (offset < width)
    hidden = torch.where(pattern == 0, torch.rand_like(x) < rate, hidden)
    order = torch.rand(batch, channels, 1, device=device).argsort(1).argsort(1)
    count = (rate * channels).round().clamp(1, channels - 1)
    hidden = torch.where(pattern == 3, order < count, hidden)
    return (~hidden & (torch.rand(shape, device=device) >= unconditional)).float()
