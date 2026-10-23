"""Finite-ensemble scores and diagnostics for value-independent masks."""

import numpy as np


def position_strata(mask, mark_limbs=False):
    """Arrays use the row-major order of hidden entries. -1 means no visible neighbour."""
    seen = mask.astype(bool)
    length = seen.shape[-1]
    t = np.arange(length)
    left = np.maximum.accumulate(np.where(seen, t, -1), axis=-1)
    right = np.minimum.accumulate(np.where(seen, t, length)[..., ::-1], axis=-1)[..., ::-1]
    distance = np.minimum(np.where(left >= 0, t - left, length), np.where(right < length, right - t, length))
    determined = np.zeros_like(seen)
    if mark_limbs:
        determined[:, :6] = seen[:, :6].sum(1, keepdims=True) >= 2
    return {
        "gap": (right - left - 1)[~seen].astype(np.int16),
        "distance": np.where(distance == length, -1, distance)[~seen].astype(np.int16),
        "visible_channels": np.broadcast_to(seen.sum(1, keepdims=True), seen.shape)[~seen].astype(np.int16),
        "determined": determined[~seen],
    }


def fair_components(target, draws):
    """K independent draws per coordinate. Keep negative finite-ensemble MSE corrections."""
    k = len(draws)
    ordered = np.sort(draws, axis=0)
    raw = np.square(draws.mean(0) - target)
    variance = draws.var(0, ddof=1) if k > 1 else np.zeros_like(target)
    weights = (2 * np.arange(1, k + 1) - k - 1)[:, None]
    correction = (weights * ordered).sum(0) / (k * max(k - 1, 1))
    return (
        {
            "mse": raw,
            "fair_mse": raw - variance / k,
            "mae": np.abs(np.median(ordered, axis=0) - target),
            "fair_crps": np.abs(draws - target).mean(0) - correction,
        },
        ordered,
        np.sqrt(variance),
    )


def intervals(target, ordered):
    size = len(ordered) + 1
    if size % 20:
        raise ValueError("Exact central intervals require K + 1 divisible by 20")
    result = {}
    for level in (50, 80, 90):
        tail = size * (100 - level) // 200
        low, high = ordered[tail - 1], ordered[-tail]
        result[f"coverage{level}"] = float(((low <= target) & (target <= high)).mean())
        result[f"width{level}"] = float((high - low).mean())
    return result


def _realism_features(values, hidden):
    interior = hidden[..., 1:] & hidden[..., :-1]
    start = hidden & ~np.pad(hidden[..., :-1], ((0, 0), (0, 0), (1, 0)))
    amplitude = values[hidden]
    offsets = np.flatnonzero(start[hidden])
    peak = np.maximum.reduceat(amplitude, offsets) - np.minimum.reduceat(amplitude, offsets)
    return {"amplitude": amplitude, "difference": np.diff(values, axis=-1)[interior], "peak_to_peak": peak}


def realism(truth, first_draw, hidden):
    from scipy.stats import wasserstein_distance

    result = {}
    actual = _realism_features(truth, hidden)
    generated = _realism_features(first_draw, hidden)
    halves = [_realism_features(truth[i::2], hidden[i::2]) for i in range(2)]
    for name, target in actual.items():
        a, b = (half[name] for half in halves)
        ref = float(wasserstein_distance(a, b)) if len(a) and len(b) else None
        raw = float(wasserstein_distance(target, generated[name])) if len(target) else None
        result[name] = {
            "count": len(target),
            "w1": raw,
            "real_halves_w1": ref,
            "ratio": raw / ref if ref and raw is not None else None,
        }
    delta = np.diff(first_draw, axis=-1)
    real_delta = np.diff(truth, axis=-1)
    for key, select in {
        "boundary_jump": hidden[..., 1:] != hidden[..., :-1],
        "interior_difference": hidden[..., 1:] & hidden[..., :-1],
    }.items():
        result[key] = {"count": int(select.sum())}
        for source, values in (("generated", delta), ("real", real_delta)):
            subset = values[select].astype(float)
            result[key][source + "_rms"] = float(np.sqrt(np.mean(subset**2))) if len(subset) else None
            result[key][source + "_mae"] = float(np.abs(subset).mean()) if len(subset) else None
    return result


def stratify(values, errors):
    keys, index, counts = np.unique(values, return_inverse=True, return_counts=True)
    average = np.bincount(index, weights=errors) / counts
    return [
        {"value": int(key), "positions": int(count), "average": float(avg)}
        for key, count, avg in zip(keys, counts, average)
    ]


def benchmark_score(truth, mask, samples, groups, scale, strata, seed=17):
    """Score complete validation targets without passing them to the imputation method."""
    from scipy.spatial.distance import pdist

    n, k = samples.shape[:2]
    if n < 2 or k < 1 or len(groups) != n or samples.shape != (len(truth), k, *truth.shape[1:]):
        raise ValueError("Expected at least two records, one group per record and K complete draws")
    if mask.shape != truth.shape or not np.isin(mask, [0, 1]).all() or not np.isfinite(truth).all():
        raise ValueError("Invalid targets or observation masks")
    hidden = mask == 0
    if not hidden.any(axis=(1, 2)).all() or not np.isfinite(samples).all():
        raise ValueError("All records need hidden targets and finite draws")
    rng = np.random.default_rng(seed)
    histogram = np.zeros(k + 1, dtype=np.int64)
    rows, parts, spreads = [], [], []
    for i, miss in enumerate(hidden):
        if not (samples[i][:, ~miss] == truth[i][~miss]).all():
            raise ValueError(f"Visible values changed for record {i}")
        target = truth[i][miss].astype(float)
        draws = samples[i][:, miss].astype(float)
        errors, ordered, spread = fair_components(target, draws)
        parts.append(errors)
        spreads.append(spread)
        row = {key: float(value.mean()) for key, value in errors.items()}
        unit = np.broadcast_to(scale[0], miss.shape)[miss]
        for key in ("mse", "fair_mse", "mae"):
            row[key + "_native"] = float((errors[key] * unit ** (1 if key == "mae" else 2)).mean())
        dispersion = pdist(draws).sum() / (k * (k - 1)) if k > 1 else 0.0
        row["fair_energy"] = float(
            (np.linalg.norm(draws - target, axis=1).mean() - dispersion) / np.sqrt(len(target))
        )
        if k > 1:
            row.update(intervals(target, ordered))
            rank = (draws < target).sum(0) + rng.integers(0, (draws == target).sum(0) + 1)
            histogram += np.bincount(rank, minlength=k + 1)
        rows.append(row)
    positions = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    by_stratum = {
        axis: {key: stratify(values, positions[key]) for key in ("fair_crps", "fair_mse", "mae")}
        for axis, values in strata.items()
    }
    bins = []
    if k > 1:
        spread = np.concatenate(spreads)
        for idx in np.array_split(np.argsort(spread), min(10, len(spread))):
            bins.append(
                {
                    "positions": len(idx),
                    "mean_sd": float(spread[idx].mean()),
                    "rmse": float(np.sqrt(positions["mse"][idx].mean())),
                }
            )
    return {
        "records": n,
        "groups": len(set(groups)),
        "draws": k,
        "hidden": int(hidden.sum()),
        "missing_fraction": float(hidden.mean()),
        "metrics": {key: float(np.mean([row[key] for row in rows])) for key in rows[0]},
        "per_record": rows,
        "rank_histogram": histogram.tolist() if k > 1 else None,
        "spread_error": bins,
        "by_stratum": by_stratum,
        "realism": realism(truth, samples[:, 0], hidden),
    }
