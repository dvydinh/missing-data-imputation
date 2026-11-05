from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..common import file_hash, require_complete, write_json


def report(evaluation_runs: list[Path], output: Path, expected_jobs: list[str] | None = None):
    if not evaluation_runs:
        raise ValueError("No completed evaluation runs supplied")
    rows, sources, bound_rows = [], [], []
    for run in evaluation_runs:
        manifest = require_complete(run, "evaluate")
        provenance = json.loads((run / "evaluation.json").read_text())
        if file_hash(run / "evaluation_targets.npz") != provenance["target_sha256"]:
            raise ValueError("Evaluation target hash mismatch")
        if file_hash(run / "metrics.json") != provenance["metrics_sha256"]:
            raise ValueError("Evaluation metric hash mismatch")
        if file_hash(run / "bound_diagnostics.json") != provenance["bounds_sha256"]:
            raise ValueError("Bound diagnostic hash mismatch")
        metrics = json.loads((run / "metrics.json").read_text())
        config = manifest["config"]
        case = {
            key: config[key]
            for key in (
                "dataset",
                "distribution",
                "job_id",
                "seed",
                "pattern",
                "missing_rate",
                "mechanism",
                "gamma",
                "prior_source",
            )
        }
        case["realized_missing_fraction"] = provenance["realized_missing_fraction"]
        for bound in json.loads((run / "bound_diagnostics.json").read_text()):
            bound_rows.append({**case, **bound})
        for model, values in metrics.items():
            if file_hash(run / f"predictions_{model}.npz") != values["predictions_sha256"]:
                raise ValueError(f"Prediction hash mismatch: {model}")
            rows.append(
                {
                    **case,
                    "model": model,
                    **values["metrics"],
                }
            )
        sources.append({"run": str(run.resolve()), "metrics_sha256": file_hash(run / "metrics.json")})
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    if table.duplicated(["job_id", "model"]).any():
        raise ValueError("Multiple attempts for one job; select one complete attempt explicitly")
    table.to_csv(output / "results.csv", index=False)
    pd.DataFrame(bound_rows).to_csv(output / "bounds.csv", index=False)
    metrics = ["mse", "mae", "crps", "energy", "coverage90", "width90"]
    summary = table.groupby(
        ["dataset", "distribution", "pattern", "missing_rate", "mechanism", "gamma", "prior_source", "model"]
    )[metrics].agg(["mean", "std", "count"])
    summary.to_csv(output / "summary.csv")
    coverage = table.groupby(["dataset", "model"])["job_id"].nunique().rename("jobs_scored")
    coverage = coverage.reset_index()
    coverage["dataset_jobs"] = coverage["dataset"].map(table.groupby("dataset")["job_id"].nunique())
    coverage.to_csv(output / "model_coverage.csv", index=False)
    full = coverage.loc[coverage.jobs_scored == coverage.dataset_jobs, ["dataset", "model"]]
    matched = table.merge(full, on=["dataset", "model"], validate="many_to_one")
    macro = matched.groupby(["dataset", "model"], as_index=False)[metrics].mean()
    (output / "tables.tex").write_text(macro.to_latex(index=False, float_format="%.5f"), encoding="utf-8")
    write_json(
        output / "provenance.json",
        {
            "sources": sources,
            "included_jobs": sorted(set(table["job_id"])),
            "missing_jobs": sorted(set(expected_jobs) - set(table["job_id"])) if expected_jobs else None,
        },
    )
    (output / "analysis.md").write_text(
        "# Results interpretation\n\n"
        "The accompanying tables contain completed runs only. Interpret the effect sizes, paired seed comparisons, "
        "joint uncertainty, mechanism feasibility, and computational cost before drawing conclusions. "
        "Finite-reference bounds do not certify population or individual-record coverage.\n",
        encoding="utf-8",
    )
