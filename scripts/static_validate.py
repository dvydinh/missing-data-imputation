"""Validate the source tree and both Colab release formats without running models."""

import ast
import base64
import io
import json
import re
import tomllib
from zipfile import ZipFile

from build_generator_notebooks import JOBS, LOCAL, ROOT, TARGET, files, notebook

PACKAGE = ROOT / "src/diffusion_imputation"


def check_imports(path, tree):
    """Resolve project imports, including imports inside CLI dispatch functions."""
    for statement in ast.walk(tree):
        if not isinstance(statement, ast.ImportFrom):
            continue
        module = statement.module or ""
        if statement.level:
            base = path.parents[statement.level - 1]
        elif module.split(".")[0] == PACKAGE.name:
            base = PACKAGE.parent
        else:
            continue
        target = base.joinpath(*module.split("."))
        if target.is_dir() and (target / "__init__.py").is_file():
            continue
        if not target.with_suffix(".py").is_file():
            raise ValueError(f"{path.name}:{statement.lineno}: unresolved module {module}")
        source = ast.parse(target.with_suffix(".py").read_text())
        symbols = {n.name for n in source.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        symbols.update(
            var.id
            for n in source.body
            if isinstance(n, ast.Assign)
            for var in n.targets
            if isinstance(var, ast.Name)
        )
        for name in statement.names:
            if name.name not in symbols:
                raise ValueError(f"{path.name}:{statement.lineno}: unresolved {module}.{name.name}")


def check_sources():
    paths = [p for directory in (PACKAGE, ROOT / "tests", ROOT / "scripts") for p in directory.rglob("*.py")]
    for path in paths:
        source = path.read_text()
        compile(source, str(path), "exec")
        if not path.is_relative_to(ROOT / "scripts"):
            check_imports(path, ast.parse(source))
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = metadata["project"]
    if "colab" not in project["optional-dependencies"] or not (ROOT / project["readme"]).is_file():
        raise ValueError("Missing Colab dependencies or README")
    for path in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *(ROOT / "notebooks").rglob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if link.lstrip("./").startswith(("report/", "docs/")):
                continue
            if "://" not in link and not (path.parent / link.split("#")[0]).exists():
                raise ValueError(f"Broken local link in {path.name}: {link}")
    return len(paths)


def check_protocol():
    for path in (ROOT / "configs").rglob("*.json"):
        config = json.loads(path.read_text())
        if "jobs" in config:
            ids = [job["job_id"] for job in config["jobs"]]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate job IDs in {path.name}")
    protocol = json.loads((ROOT / "configs/generator/protocol.json").read_text())
    reference = json.loads((ROOT / "configs/generator/reference.json").read_text())
    original = json.loads((ROOT / "configs/legacy/stage1/confirmatory.json").read_text())
    if any(original.get(key) != value for key, value in reference.items()):
        raise ValueError("The R0 reference has drifted from the original configuration")
    if protocol["study_id"] == original["study_id"] or set(protocol["cohorts"]) != {"gas", "ptbxl"}:
        raise ValueError("Check the validation study identifier and cohorts")
    for cohort in protocol["cohorts"].values():
        if not re.fullmatch("[a-f0-9]{64}", cohort["sha256"]):
            raise ValueError("Invalid input digest")


def check_snapshot(source):
    payload = next(
        node.value.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "payload"
    )
    with ZipFile(io.BytesIO(base64.b64decode(payload, validate=True))) as archive:
        expected = [*files(ROOT), "README.md"]
        if archive.namelist() != expected:
            raise ValueError("Unexpected bundled files")
        for name in expected:
            if archive.read(name) != (ROOT / name).read_bytes():
                raise ValueError(f"Bundled source is stale: {name}")


def check_notebooks(folder, bundled):
    present = {p.stem for p in folder.glob("*.ipynb")}
    if present != set(JOBS):
        raise ValueError(f"Unexpected notebook set in {folder}. Rebuild the Colab release.")
    for stem, (action, _) in JOBS.items():
        path = folder / f"{stem}.ipynb"
        value = json.loads(path.read_text())
        expected = notebook(stem, bundled=bundled)
        if value != expected:
            raise ValueError(f"Stale {path.name}. Run python scripts/build_generator_notebooks.py")
        if value["nbformat"] != 4 or len({c["id"] for c in value["cells"]}) != len(value["cells"]):
            raise ValueError(f"Invalid notebook structure in {path.name}")
        for cell in value["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if cell["outputs"] or cell["execution_count"] is not None or "input(" in source:
                raise ValueError(f"Unexpected execution state or prompt in {path.name}")
            compile(source, f"{path.name}/{cell['id']}", "exec")
        if action != "harness" and value["metadata"].get("accelerator") != "GPU":
            raise ValueError(f"Missing GPU hint in {path.name}")
        if bundled:
            check_snapshot("".join(value["cells"][1]["source"]))


def main():
    count = check_sources()
    check_protocol()
    check_notebooks(TARGET, bundled=False)
    if LOCAL.exists():
        check_notebooks(LOCAL, bundled=True)
    print(f"Validated {count} Python files, {len(JOBS)} Colab entry points and the validation protocol.")


if __name__ == "__main__":
    main()
