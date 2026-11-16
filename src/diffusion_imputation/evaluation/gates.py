"""Predefined validation contrasts. These are screening decisions for one training seed."""

import numpy as np

CASES = ("entry", "block", "blackout")
CLASSICAL = ("mean", "knn", "interpolation", "ccr")


def contrast(left, right, groups, repeats, seed):
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    if delta.shape != (len(groups),) or len(delta) < 2 or not np.isfinite(delta).all():
        raise ValueError("Paired differences require matching finite record scores")
    unique, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    totals = np.bincount(idx, weights=delta)
    interval = None
    if len(unique) >= 2:
        boot = np.random.default_rng(seed).integers(len(unique), size=(repeats, len(unique)))
        means = totals[boot].sum(1) / counts[boot].sum(1)
        interval = np.percentile(means, [2.5, 97.5]).tolist()
    return {
        "difference": float(delta.mean()),
        "paired_record_se": float(delta.std(ddof=1) / np.sqrt(len(delta))),
        "groups": len(unique),
        "group_bootstrap95": interval,
    }


def passes_keep_rule(comparisons):
    gains = 0
    for case in CASES:
        delta = comparisons[case]["difference"]
        margin = 2 * comparisons[case]["paired_record_se"]
        if delta > margin:
            return False
        gains += int(delta < -margin)
    return gains >= 2


def gate_table(scores, groups, config):
    def compare(left, right, case):
        args = (config["bootstrap_repeats"], config["validation_seed"])
        a, b = scores[left][case], scores[right][case]
        row = contrast(a, b, groups, *args)
        if config["dataset"] == "gas":
            wider = [f"{g.rsplit('-', 1)[0]}-{int(g.rsplit('-', 1)[1]) // 4}" for g in groups]
            row["twenty_minute"] = contrast(a, b, wider, *args)
        return row

    averages = {
        method: {case: float(np.mean(values[case])) for case in CASES} for method, values in scores.items()
    }
    incumbent = "R0"
    ladder = {}
    for index in range(1, 5):
        name, previous = f"R{index}", f"R{index - 1}"
        paired = {case: compare(name, incumbent, case) for case in CASES}
        keep = passes_keep_rule(paired)
        ladder[name] = {
            "against": incumbent,
            "paired": paired,
            "against_previous": {case: compare(name, previous, case) for case in CASES},
            "kept": keep,
        }
        if keep:
            incumbent = name
    cases = {}
    for case in CASES:
        baseline = min(CLASSICAL, key=lambda name: averages[name][case])
        row = compare(incumbent, baseline, case)
        interval = row["group_bootstrap95"]
        if case == "entry":
            passed = averages[incumbent][case] <= 1.25 * averages[baseline][case]
        else:
            passed = interval is not None and interval[1] < 0
        cases[case] = {"best_classical": baseline, **row, "passed": passed}
    verdict = "pass" if cases["entry"]["passed"] else "entry_exception"
    if not all(cases[key]["passed"] for key in ("block", "blackout")):
        verdict = "stop_mnar"
    return {
        "dataset": config["dataset"],
        "seed": config["seed"],
        "records": len(groups),
        "draws": config["gate_draws"],
        "fair_crps": averages,
        "ladder": ladder,
        "selected": incumbent,
        "gate_cases": cases,
        "verdict": verdict,
    }
