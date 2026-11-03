from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from ..common import compatible_source, require_colab, source_hash
from .config import load_config, phase_signature


def latest(workspace: Path, config: dict, phase: str):
    folder = workspace / "studies" / config["study_id"] / "jobs"
    signature = phase_signature(config, phase)
    digest = source_hash()
    matches = []
    for path in folder.glob(f"*/{phase}/*/manifest.json"):
        status_path = path.parent / "status.json"
        if not status_path.exists():
            continue
        manifest = json.loads(path.read_text())
        status = json.loads(status_path.read_text())
        if (
            status.get("status") == "complete"
            and manifest.get("phase_signature") == signature
            and compatible_source(manifest.get("source_sha256"), phase, digest)
            and (phase not in {"identify", "evaluate"} or manifest["config"]["job_id"] == config["job_id"])
        ):
            matches.append(path.parent)
    return sorted(matches, key=lambda p: p.name)[-1] if matches else None


def execute(
    config_path: Path,
    job: str,
    workspace: Path,
    phase: str,
    allow_prerequisites=False,
    resume_run: Path | None = None,
):
    require_colab()
    config = load_config(config_path, job)
    existing = latest(workspace, config, phase)
    if resume_run is not None and phase != "train":
        raise ValueError("A resume checkpoint applies only to training")
    if existing is not None and resume_run is None:
        print(f"Reusing complete {phase} run: {existing}", flush=True)
        return existing
    arguments = []
    if resume_run is not None:
        arguments.extend(["--resume-run", str(resume_run)])
    dependencies = {
        "train": [("prepare", "--data-run")],
        "identify": [("prepare", "--data-run"), ("train", "--train-run")],
        "evaluate": [("identify", "--identify-run")],
    }
    for parent, flag in dependencies.get(phase, []):
        input_run = latest(workspace, config, parent)
        if phase == "identify" and parent == "prepare":
            training_run = latest(workspace, config, "train")
            if training_run is not None:
                manifest = json.loads((training_run / "manifest.json").read_text())
                input_run = Path(manifest["inputs"]["data_run"])
        if input_run is None and allow_prerequisites:
            input_run = execute(config_path, job, workspace, parent, True)
        if input_run is None:
            raise RuntimeError(
                f"Missing complete {parent} prerequisite for {job}. Run its sprint notebook first."
            )
        arguments.extend([flag, str(input_run)])
    command = [
        sys.executable,
        "-u",
        "-m",
        "diffusion_imputation.cli",
        phase,
        "--config",
        str(config_path),
        "--job",
        job,
        "--workspace",
        str(workspace),
        *arguments,
    ]
    environment = os.environ.copy()
    source_root = str(Path(__file__).resolve().parents[2])
    inherited_paths = environment.get("PYTHONPATH", "").split(os.pathsep)
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([source_root, *filter(None, inherited_paths)]))
    process = subprocess.run(command, env=environment, stderr=subprocess.PIPE, text=True)
    if process.returncode:
        details = process.stderr.strip() or "The subprocess did not write to stderr."
        raise RuntimeError(f"{phase} failed for {job} (exit {process.returncode}).\n{details}")
    if process.stderr:
        print(process.stderr, end="", file=sys.stderr, flush=True)
    result = latest(workspace, config, phase)
    if result is None:
        raise RuntimeError("The subprocess returned without a matching complete artifact")
    return result
