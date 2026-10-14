from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        digest.update(str(path.relative_to(Path(__file__).parent)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def compatible_source(recorded_digest: str | None, phase: str, current_digest: str) -> bool:
    if recorded_digest == current_digest:
        return True
    if phase not in {
        "prepare",
        "train",
        "checks",
        "identify",
        "evaluate",
        "controls",
        "query",
        "csdi",
        "resume",
    }:
        return False
    compatibility = Path(__file__).resolve().parents[2] / "configs/legacy/stage1_source_compatibility.json"
    if not compatibility.is_file():
        return False
    predecessors = json.loads(compatibility.read_text()).get(current_digest, {})
    return phase in predecessors.get(recorded_digest, [])


def require_colab() -> None:
    if not Path("/content").exists() or "google.colab" not in sys.modules:
        try:
            import google.colab  # noqa: F401
        except ImportError as error:
            raise RuntimeError("Execute research commands in Google Colab.") from error
        if not Path("/content").exists():
            raise RuntimeError("Execute research commands in Google Colab.")


def cuda_device(min_vram_gb: float = 0.0):
    import torch

    require_colab()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA runtime is required for neural training and generation.")
    properties = torch.cuda.get_device_properties(0)
    if properties.total_memory < min_vram_gb * 1e9:
        raise RuntimeError(
            f"Allocated device: {properties.name}, {properties.total_memory / 1e9:.2f} GB; "
            f"requested minimum: {min_vram_gb:.2f} GB. Change the runtime or the explicit minimum."
        )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return torch.device("cuda:0")


def new_run(workspace: Path, phase: str, config: dict, inputs: dict | None = None) -> Path:
    from .legacy.config import phase_signature

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = workspace / "studies" / config["study_id"] / "jobs" / config["job_id"]
    run = root / phase / f"{stamp}-{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    packages = {}
    for name in ("torch", "numpy", "scipy", "pandas", "scikit-learn", "wfdb"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    write_json(
        run / "manifest.json",
        {
            "phase": phase,
            "config": config,
            "inputs": inputs or {},
            "created_utc": stamp,
            "source_sha256": source_hash(),
            "phase_signature": phase_signature(config, phase),
            "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "python": platform.python_version(),
            "packages": packages,
            "status": "running",
        },
    )
    return run


@contextmanager
def phase_status(run: Path):
    write_json(run / "status.json", {"status": "running"})
    try:
        yield
    except BaseException as error:
        write_json(
            run / "status.json",
            {"status": "failed", "error_type": type(error).__name__, "message": str(error)},
        )
        raise
    else:
        write_json(run / "status.json", {"status": "complete"})


def require_complete(run: Path, phase: str | None = None) -> dict:
    status = json.loads((run / "status.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    if status["status"] != "complete" or (phase and manifest["phase"] != phase):
        raise ValueError(f"Expected a complete {phase or 'input'} run: {run}")
    return manifest
