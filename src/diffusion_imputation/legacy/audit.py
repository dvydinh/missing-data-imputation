from __future__ import annotations

import json
from pathlib import Path

from ..common import source_hash, write_json
from .config import load_config
from .runner import latest


def audit_study(config_path: Path, workspace: Path, output: Path):
    configured = json.loads(config_path.read_text())
    cases = []
    for job in configured["jobs"]:
        config = load_config(config_path, job["job_id"])
        phases = {
            phase: latest(workspace, config, phase) for phase in ("prepare", "train", "identify", "evaluate")
        }
        cases.append(
            {
                "job_id": job["job_id"],
                "phases": {key: str(path) if path else None for key, path in phases.items()},
                "complete": all(path is not None for path in phases.values()),
            }
        )
    evidence = {}
    if config_path.stem == "pilot":
        by_job = {case["job_id"]: case for case in cases}
        primary = by_job["controlled-gaussian-s17-entry-r50"]
        primary_config = load_config(config_path, primary["job_id"])
        reference = latest(workspace, primary_config, "checks")
        measured = [case for case in cases if case["job_id"].startswith(("ptbxl-", "gas-"))]
        report_root = workspace / "studies" / primary_config["study_id"] / "jobs"
        reports = []
        for path in report_root.glob("*/report/*/provenance.json"):
            status = path.parent / "status.json"
            if status.exists() and json.loads(status.read_text()).get("status") == "complete":
                report = json.loads(path.read_text())
                if any(source["run"] == primary["phases"]["evaluate"] for source in report["sources"]):
                    reports.append(str(path.parent))
        evidence = {
            "mathematical_reference": str(reference) if reference else None,
            "primary_learned_diffusion_pilot": primary["complete"],
            "measured_cohorts_prepared": len(measured) == 2
            and all(case["phases"]["prepare"] for case in measured),
            "verified_pilot_report": reports[-1] if reports else None,
            "remaining_manual_review": [
                "inspect recorded CUDA and resume test results",
                "review witness feasibility and sampling cost",
                "record the continuation decision",
            ],
        }
    value = {
        "source_sha256": source_hash(),
        "configured_cases": len(cases),
        "complete_cases": sum(case["complete"] for case in cases),
        "cases": cases,
        "milestone_evidence": evidence,
    }
    write_json(output, value)
    return value
