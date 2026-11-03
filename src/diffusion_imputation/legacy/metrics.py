"""Pilot scoring rules, retained only for the earlier studies."""

from __future__ import annotations

import numpy as np


def score(truth, observed, mask, samples, groups, scale, seed=17):
    if samples.shape[0] != len(truth) or samples.shape[2:] != truth.shape[1:]:
        raise ValueError("Prediction dimensions do not match ground truth")
    if not np.isfinite(samples).all():
        raise FloatingPointError("Non-finite imputations")
    visible = np.broadcast_to(mask[:, None].astype(bool), samples.shape)
    reference = np.broadcast_to(observed[:, None], samples.shape)
    if not np.array_equal(samples[visible], reference[visible]):
        raise ValueError("Observed-value preservation failed")
    rows = []
    for index in range(len(truth)):
        missing = ~mask[index].astype(bool)
        if not missing.any():
            continue
        target = truth[index][missing].astype(float)
        ensemble = samples[index][:, missing].astype(float)
        n = len(ensemble)
        mean, median = ensemble.mean(0), np.median(ensemble, 0)
        ordered = np.sort(ensemble, axis=0)
        coefficients = (2 * np.arange(1, n + 1) - n - 1)[:, None]
        crps = np.abs(ensemble - target).mean(0) - (coefficients * ordered).sum(0) / n**2
        norm = np.sqrt(len(target))
        first = np.linalg.norm(ensemble - target, axis=1).mean() / norm
        second = sum(np.linalg.norm(ensemble - member, axis=1).sum() for member in ensemble) / (n**2 * norm)
        lo, hi = np.quantile(ensemble, [0.05, 0.95], axis=0)
        native_scale = np.broadcast_to(scale[0], truth[index].shape)[missing]
        rows.append(
            {
                "record": index,
                "group": str(groups[index]),
                "missing_entries": int(missing.sum()),
                "mse": float(np.square(mean - target).mean()),
                "mae": float(np.abs(median - target).mean()),
                "crps": float(crps.mean()),
                "energy": float(first - 0.5 * second),
                "fair_energy": float(first - 0.5 * second * n / (n - 1)) if n > 1 else float(first),
                "fair_crps": float(
                    (
                        np.abs(ensemble - target).mean(0) - (coefficients * ordered).sum(0) / (n * (n - 1))
                    ).mean()
                )
                if n > 1
                else float(crps.mean()),
                "coverage90": float(((lo <= target) & (target <= hi)).mean()),
                "width90": float((hi - lo).mean()),
                "mse_native": float(np.square((mean - target) * native_scale).mean()),
                "mae_native": float((np.abs(median - target) * native_scale).mean()),
            }
        )
    if not rows:
        raise ValueError("No hidden ground-truth entries")
    keys = [k for k in rows[0] if k not in {"record", "group", "missing_entries"}]
    means = {key: float(np.mean([r[key] for r in rows])) for key in keys}
    unique = sorted({r["group"] for r in rows})
    grouped = {
        key: np.asarray([np.mean([r[key] for r in rows if r["group"] == group]) for group in unique])
        for key in keys
    }
    rng = np.random.default_rng(seed)
    if len(unique) >= 2:
        indices = rng.integers(len(unique), size=(1000, len(unique)))
        group_sizes = np.asarray([sum(r["group"] == group for r in rows) for group in unique])
        intervals = {
            key: np.quantile(
                (values[indices] * group_sizes[indices]).sum(1) / group_sizes[indices].sum(1), [0.025, 0.975]
            ).tolist()
            for key, values in grouped.items()
        }
    else:
        intervals = {key: None for key in keys}
    return {
        "aggregation": "macro_record",
        "metrics": means,
        "group_bootstrap95": intervals,
        "n_groups": len(unique),
        "records": rows,
    }
