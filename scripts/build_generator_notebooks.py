"""Create matched Git and self-contained Colab notebooks without executing any experiment."""

import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks/prerequisites/01_initial_checks"
LOCAL = ROOT / "deliverables/generator-colab"
JOBS = {
    "1001_harness_selfcheck_CPU": ("harness", "Check the Gaussian oracle, inputs and ECG lead algebra"),
    "1101_ladder_ptbxl_GPU": ("ptbxl", "Validate the generator on PTB-XL"),
    "1102_ladder_gas_GPU": ("gas", "Validate the generator on UCI Gas"),
}


def files(root):
    sources = sorted((root / "src/diffusion_imputation").rglob("*.py"))
    return [str(path.relative_to(root)) for path in sources] + [
        "configs/generator/protocol.json",
        "configs/generator/reference.json",
        "tests/colab/test_generator.py",
        "pyproject.toml",
    ]


def signature(root):
    digest = hashlib.sha256()
    for name in files(root):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def snapshot():
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for name in [*files(ROOT), "README.md"]:
            info = ZipInfo(name)
            archive.writestr(info, (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
    return base64.b64encode(data.getvalue()).decode()


def embedded_setup():
    return f'''import base64
import io
import tempfile
from pathlib import Path
from zipfile import ZipFile

REPO = Path(tempfile.mkdtemp(dir="/content", prefix="generator-validation-"))
payload = "{snapshot()}"
with ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
    for name in archive.namelist():
        path = (REPO / name).resolve()
        if not path.is_relative_to(REPO):
            raise ValueError("Invalid source archive path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read(name))
del payload'''


def setup_check(release):
    return f'''import hashlib
import os
import subprocess
import sys

paths = sorted((REPO / "src/diffusion_imputation").rglob("*.py"))
paths += [
    REPO / "configs/generator/protocol.json",
    REPO / "configs/generator/reference.json",
    REPO / "tests/colab/test_generator.py",
    REPO / "pyproject.toml",
]
digest = hashlib.sha256()
for path in paths:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {{path.name}}. Use the matching release or bundled notebook.")
    digest.update(str(path.relative_to(REPO)).encode())
    digest.update(path.read_bytes())
if digest.hexdigest() != "{release}":
    raise RuntimeError("The code differs from this notebook. Use the matching revision or bundled notebook.")
os.chdir(REPO)
os.environ["PYTHONPATH"] = str(REPO / "src")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-e", str(REPO) + "[colab]"], check=True)
print("Verified source release " + digest.hexdigest()[:12])'''


def notebook(stem, bundled=False):
    action, title = JOBS[stem]
    templates = ROOT / "scripts/colab"
    study = json.loads((ROOT / "configs/generator/protocol.json").read_text())["study_id"]
    setup = (templates / "checkout.py").read_text() + "\n\nREPO = checkout()"
    launch = (templates / "launch.py").read_text() + f'\n\nlaunch("{action}", "{study}")'
    release = signature(ROOT)
    runtime = "CPU" if action == "harness" else "GPU"
    note = "The source is included." if bundled else "Enable the repository secrets."
    order = "Run this first." if action == "harness" else "Run after 1001. Use one session per dataset."
    description = f"# {title}\n\n{order} Select {runtime} and use Run all. {note} Authorize Drive access."
    blocks = [
        ("markdown", description),
        ("code", embedded_setup() if bundled else setup),
        ("code", setup_check(release)),
        ("code", 'from google.colab import drive\n\ndrive.mount("/content/drive")'),
    ]
    if action == "harness":
        blocks.append(
            (
                "code",
                'subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/colab/test_generator.py"], check=True)',
            )
        )
    blocks.append(("code", launch))
    result = []
    for index, (kind, code) in enumerate(blocks):
        cell = {
            "id": hashlib.sha256(f"{stem}/{index}".encode()).hexdigest()[:12],
            "cell_type": kind,
            "metadata": {},
            "source": code.strip().splitlines(keepends=True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        result.append(cell)
    metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "diffusion_imputation": {"action": action, "release_hash": release, "bundled": bundled},
    }
    if runtime == "GPU":
        metadata["accelerator"] = "GPU"
    return {"cells": result, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}


def main():
    for folder in (TARGET, LOCAL):
        folder.mkdir(parents=True, exist_ok=True)
        for stem in JOBS:
            content = notebook(stem, bundled=folder == LOCAL)
            (folder / f"{stem}.ipynb").write_text(json.dumps(content, indent=1) + "\n")
    print(f"Matched source: {signature(ROOT)}")


if __name__ == "__main__":
    main()
