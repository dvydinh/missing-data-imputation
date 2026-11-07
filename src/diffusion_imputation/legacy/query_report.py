from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import (
    compatible_source,
    file_hash,
    new_run,
    phase_status,
    require_complete,
    source_hash,
    write_json,
)
from ..identification.query import paired_endpoint_check


def verified_run(workspace, protocol, job, phase, parent=None):
    folder = workspace / "studies" / protocol["study_id"] / "jobs" / job / phase
    for path in sorted(folder.glob("*/manifest.json"), reverse=True):
        run = path.parent
        if not (run / "status.json").is_file():
            continue
        if json.loads((run / "status.json").read_text())["status"] != "complete":
            continue
        manifest = require_complete(run, phase)
        if not compatible_source(manifest["source_sha256"], phase, source_hash()) or any(
            manifest["config"].get(k) != v for k, v in protocol.items()
        ):
            continue
        if parent and manifest["inputs"].get("query") != str(parent):
            continue
        for filename, digest in json.loads((run / "artifacts.json").read_text()).items():
            if file_hash(run / filename) != digest:
                raise ValueError(f"Artifact checksum mismatch: {run / filename}")
        return run
    raise FileNotFoundError(f"No matching complete {phase} for {job} in {folder}")


def query_report(workspace, protocol):
    seed = protocol["seed"]
    controls = verified_run(workspace, protocol, "controlled-two-worlds", "controls")
    inputs = {"controls": str(controls)}
    for dataset in ("gas", "ptbxl"):
        job = f"{dataset}-s{seed}-block-r50"
        query = verified_run(workspace, protocol, job, "query")
        inputs[dataset] = str(query)
        inputs[f"csdi_{dataset}"] = str(verified_run(workspace, protocol, job, "csdi", query))
    run = new_run(workspace, "report", {**protocol, "job_id": "query-report"}, inputs)
    with phase_status(run):
        bounds, audit, metrics, rectifiers, paired = [], [], [], [], []
        coverage = pd.read_csv(controls / "coverage.csv")
        coverage.groupby("sign").agg(repetitions=("covered", "size"), coverage=("covered", "mean")).to_csv(
            run / "control_coverage.csv"
        )

        for dataset in ("gas", "ptbxl"):
            for mechanism in [*protocol["mechanisms"], "entry50_cell_mnar_positive"]:
                keys = {
                    "dataset": dataset,
                    "mechanism": "cell_mnar_positive" if mechanism.startswith("entry50") else mechanism,
                    "pattern": "entry" if mechanism.startswith("entry50") else protocol["pattern"],
                    "missing_rate": protocol["missing_rate"],
                    "seed": seed,
                }
                folder = Path(inputs[dataset]) / mechanism
                values = json.loads((folder / "imputation_metrics.json").read_text())
                values["csdi"] = json.loads(
                    (Path(inputs[f"csdi_{dataset}"]) / f"{mechanism}.json").read_text()
                )
                for name, record in values.items():
                    metrics.append({**keys, "method": name, **record["metrics"]})
                    baseline = values["interpolation"]["records"]
                    records = record["records"]
                    if [(r["record"], r["group"]) for r in records] != [
                        (r["record"], r["group"]) for r in baseline
                    ]:
                        raise ValueError("Paired metrics require the same records in the same order")
                    for metric in ("mse", "mae", "fair_crps", "fair_energy"):
                        contrast = paired_endpoint_check(
                            np.array([r[metric] for r in baseline]),
                            np.array([r[metric] for r in records]),
                            np.ones(len(records)),
                            np.array([r["group"] for r in records]),
                            protocol["bootstrap_repetitions"],
                            seed,
                        )
                        paired.append(
                            {
                                **keys,
                                "method": name,
                                "metric": metric,
                                "comparator": "interpolation",
                                "difference": contrast["paired_difference"],
                                "bootstrap95": contrast["group_bootstrap95"],
                            }
                        )
                if mechanism == "entry50_cell_mnar_positive":
                    continue
                for ref in protocol["reference_sources"]:
                    for target, filename in (
                        (bounds, "bounds.json"),
                        (audit, "audit.json"),
                        (rectifiers, "residuals.json"),
                    ):
                        target.extend(
                            {**keys, "reference": ref, **row}
                            for row in json.loads((folder / ref / filename).read_text())
                        )
        for name, rows in (
            ("bounds", bounds),
            ("endpoint_audit", audit),
            ("imputation", metrics),
            ("paired_imputation", paired),
            ("residuals", rectifiers),
        ):
            pd.DataFrame(rows).to_csv(run / f"{name}.csv", index=False)
        write_json(run / "inputs.json", inputs)

        with zipfile.ZipFile(run / "analysis_bundle.zip", "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for p in [*sorted(run.glob("*.csv")), run / "inputs.json", run / "manifest.json"]:
                bundle.write(p, p.name)
            for label, parent in inputs.items():
                for p in sorted(Path(parent).rglob("*")):
                    if p.suffix in {".json", ".jsonl", ".csv"}:
                        bundle.write(p, str(Path("sources") / label / p.relative_to(parent)))

    print(f"Analysis bundle: {run / 'analysis_bundle.zip'}", flush=True)
    return run
