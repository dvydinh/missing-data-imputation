"""Repeated independent four-atom cohorts with a known prior and known targets."""

import numpy as np
import pandas as pd

from ..common import file_hash, new_run, phase_status, write_json
from ..identification.program import MechanismProgram
from .checks import finite_reference_check


def run_controls(workspace, protocol):
    run = new_run(workspace, "controls", {**protocol, "job_id": "controlled-two-worlds"})
    with phase_status(run):
        write_json(run / "exact.json", finite_reference_check())
        features = np.zeros((4, 8))
        features[0, ::2] = 1
        features[1, [4, 6]] = 1
        features[2, 1::2] = 1
        features[3, [3, 7]] = 1
        numerator, denominator = np.zeros(8), np.zeros(8)
        numerator[6], denominator[[4, 6]] = 0.25, 0.25
        n = 512
        radius = np.sqrt(np.log(2 * len(features) / 0.05) / (2 * n))
        rows = []
        for rep in range(protocol["coverage_repetitions"]):
            rng = np.random.default_rng(np.random.SeedSequence([protocol["seed"], rep]))
            for sign in (-1, 1):
                atoms = rng.integers(4, size=n)
                prob = 0.5 + sign * 0.25 * np.array([1, -1, -1, 1])[atoms]
                masks = (rng.random(n) >= prob).astype(int)
                moments = features[:, 2 * atoms + masks].mean(axis=1)
                prog = MechanismProgram(features / 4, moments, np.full(4, radius), 4, 2, 0.25, 0.75)
                target = 0.5 + sign * 0.25
                try:
                    _, lo = prog.fractional_bound(numerator, denominator, False)
                    _, hi = prog.fractional_bound(numerator, denominator, True)
                except RuntimeError as error:
                    if "problem is infeasible" not in str(error).lower():
                        raise
                    rows.append(
                        dict(repetition=rep, sign=sign, target=target, status="infeasible", covered=False)
                    )
                    continue
                rows.append(
                    dict(
                        repetition=rep,
                        sign=sign,
                        target=target,
                        status="estimated",
                        lower=lo,
                        upper=hi,
                        covered=lo - 1e-9 <= target <= hi + 1e-9,
                    )
                )
        pd.DataFrame(rows).to_csv(run / "coverage.csv", index=False)
        write_json(run / "artifacts.json", {p: file_hash(run / p) for p in ("exact.json", "coverage.csv")})
    print(f"Completed control experiments: {run}", flush=True)
    return run
