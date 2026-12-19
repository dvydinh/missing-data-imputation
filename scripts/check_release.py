"""Check the archived study, evidence and report without running a Colab cell."""

import argparse
import ast
import base64
import hashlib
import io
import json
import math
import re
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import nbformat

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
RELEASE = "6e26c8fd2b592da6bf5b619d0e073338cc6a6a34dc637212133095e7a440123f"
ARCHIVES = {
    RELEASE: "post_g1",
    "902d42870d9e0f3af066d7506303a54f6e4938fa347fccaa32d91cecbb781343": "wp1",
    "3db8aaa66c4fa47879849347d299120ecfdaba1b9beb31c0e062e0c8d417d1cf": "template",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def archive_sources(encoded, seen, sources):
    data = base64.b64decode(encoded, validate=True)
    digest = hashlib.sha256(data).hexdigest()
    require(digest in ARCHIVES, f"Unknown embedded archive {digest}")
    if digest in seen:
        return
    seen.add(digest)
    group = ARCHIVES[digest]
    with ZipFile(io.BytesIO(data)) as archive:
        require(archive.testzip() is None, f"Damaged {group} archive")
        if group == "template":
            return
        for name in archive.namelist():
            content = archive.read(name)
            if name.startswith(("src/", "configs/", "tests/")) or name == "pyproject.toml":
                require((ROOT / name).read_bytes() == content, f"{name} differs from the {group} release")
            elif name in {"study.py", "gas_wp1.py", "ptb_wp1.py", "rules.txt"}:
                sources[f"{group}/{name}"] = content.decode()


def check_workers(folder, sources):
    """Compare the readable Python files with the code executed on Colab."""
    workers = folder / "workers"
    for name in ("study.py", "gas_wp1.py", "ptb_wp1.py"):
        require((workers / name).read_bytes() == sources[f"post_g1/{name}"].encode(), f"Stale mirror: {name}")
    schedule = (workers / "tier_a.py").read_bytes()
    for lane in range(1, 11):
        name = f"01_tier_a/A{lane:02d}_G4.py"
        require(sources[name].encode() == schedule, f"Unexpected scheduler in {name}")

    # 28Z accepts specific workers and update budgets. Check both members of each pair.
    group = "03_gas_schedule"
    summary = ast.parse(sources[f"{group}/28Z_Gas_five_seeds_CPU.py"])
    pins = next(
        ast.literal_eval(node.value)
        for node in summary.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "PINNED"
    )
    for i, seed in enumerate((17, 29, 43, 53, 67), start=1):
        letter = "ABCDE"[i - 1]
        updates, expected = pins[seed]
        for gpu, side, role in ((i, 1, "Train"), (i + 5, 2, "Validation")):
            name = f"{group}/GPU{gpu:02d}_28{letter}{side}_s{seed}_{role}_G4.py"
            code = sources[name]
            require(
                hashlib.sha256(code.encode()).hexdigest() == expected, f"Worker not accepted by 28Z: {name}"
            )
            require(
                f'"prior_guidance", {seed}, 512, 39, {updates}' in code, f"Unexpected 28Z settings: {name}"
            )
    print("Verified the four source mirrors, ten Tier A workers and five 28Z pairs.")


def check_notebooks(extract):
    folder = ROOT / "notebooks"
    manifest = json.loads((folder / "manifest.json").read_text())
    paths = {
        str(p.relative_to(ROOT))
        for p in folder.rglob("*.ipynb")
        if p.parent != folder / "prerequisites/01_initial_checks"
    }
    require(paths == manifest.keys(), f"Unmatched notebooks: {paths ^ manifest.keys()}")
    seen, sources = set(), {}
    for name, expected in manifest.items():
        path = ROOT / name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Changed notebook {name}")
        doc = nbformat.read(path, as_version=nbformat.NO_CONVERT)
        nbformat.validate(doc)
        worker = f"{path.parent.name}/{path.stem}.py"
        cells = []
        for cell in doc.cells:
            if cell.cell_type != "code":
                continue
            require(cell.execution_count is None and not cell.outputs, f"Saved output in {name}")
            compile(cell.source, name, "exec")
            cells.append(cell.source)
            for node in ast.walk(ast.parse(cell.source)):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                    key = getattr(node.targets[0], "id", "")
                    if key in {"payload", "template"}:
                        archive_sources(node.value.value, seen, sources)
                    if key == "study_worker":
                        sources[worker] = node.value.value
                if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "write_text":
                    value = getattr(node.args[0], "value", None)
                    if isinstance(value, str) and value.startswith('"""'):
                        sources[worker] = value
        if path.stem.startswith(("27B", "28Z")):
            sources[worker] = "\n\n".join(cells)
    require(seen == ARCHIVES.keys(), "Missing study archive")
    check_workers(folder, sources)
    for name, text in sources.items():
        if name.endswith(".py"):
            compile(text, name, "exec")
        if extract:
            destination = ROOT / "deliverables/source" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(text)
    print(f"Verified {len(manifest)} notebooks, {len(seen)} archives and {len(sources)} embedded sources.")


def check_document():
    visited, labels, refs, bib, cited = set(), [], set(), [], set()

    def visit(name):
        require(name not in visited, f"Repeated input {name}")
        visited.add(name)
        content = re.sub(r"(?<!\\)%.*", "", (REPORT / name).read_text())
        for child in re.findall(r"\\input\{([^{}#]+)\}", content):
            visit(child + ".tex")
        for diagram in re.findall(r"\\sodo\{([^{}#]+)\}", content):
            visit(f"so-do/{diagram}.tex")
            labels.append(f"fig:{diagram}")
        for filename, key in re.findall(r"\\hinhketqua\{([^{}]+)\}\{([^{}]+)\}", content):
            image = REPORT / "graphics" / (filename + ".png")
            require(image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid image {image}")
            labels.append(f"fig:{key}")
        labels.extend(re.findall(r"\\label\{([^{}#]+)\}", content))
        refs.update(re.findall(r"\\(?:eq)?ref\{([^{}]+)\}", content))
        bib.extend(re.findall(r"\\bibitem\{([^{}]+)\}", content))
        for keys in re.findall(r"\\cite\{([^{}]+)\}", content):
            cited.update(keys.split(","))

    visit("report.tex")
    visit("hcmut-report-vi.cls")
    require((REPORT / "graphics/hcmut.png").is_file(), "Missing cover logo")
    require(
        visited == {str(p.relative_to(REPORT)) for p in REPORT.rglob("*.tex")} | {"hcmut-report-vi.cls"},
        "Unreferenced source in report",
    )
    require(
        len(labels) == len(set(labels)) and refs <= set(labels), f"Check report labels: {refs - set(labels)}"
    )
    require(len(bib) == len(set(bib)) and set(bib) == cited, "Check report bibliography")
    print(f"Resolved {len(visited)} LaTeX sources, {len(labels)} labels and {len(bib)} references.")


def evidence(name):
    data = json.loads((ROOT / "evidence" / name).read_text())
    require(data["release"] == RELEASE, f"Different release in {name}")
    return data


def compare_table(name, expected):
    """Allow for rounding of both the worker console scores and the printed table."""
    text = (REPORT / "bang" / f"{name}.tex").read_text()
    rows = [re.findall(r"-?\d+,\d+", line) for line in text.splitlines() if " & " in line]
    rows = [row for row in rows if row]
    for i, (actual, target) in enumerate(zip(rows, expected, strict=True), 1):
        for item, score in zip(actual, target, strict=True):
            tolerance = 0.5 * 10 ** -len(item.split(",")[1]) + 5.01e-8
            require(
                abs(float(item.replace(",", ".")) - score) <= tolerance, f"Mismatch: {name} row {i}, {item}"
            )


def check_results():
    panels = evidence("tier_a_crps.json")["scores"]
    core = ["entry50", "block10", "block50", "block90", "blackout50"]
    order = ["mean", "knn", "interpolation", "ccr", "regressor", "ae", "vae", "diffusion", "csdi", "exact"]
    grid_order = ["diffusion", "interpolation", "regressor", "ccr", "knn", "mean", "ae", "vae"]
    count = 0
    for split, size in (("grid", 8), ("core", 9), ("controlled", 10)):
        datasets = ["gaussian", "mixture", "student_t"] if split == "controlled" else ["ptbxl", "gas"]
        rates = (10, 30, 50, 70, 90) if split == "grid" else (10, 50, 90)
        cases = (
            core if split == "core" else [f"{p}{r}" for p in ("entry", "block", "blackout") for r in rates]
        )
        seeds = {"17"} if split == "grid" else {"17", "29", "43"}
        require(set(panels[split]) == set(datasets), f"Unexpected datasets in {split}")
        for dataset in datasets:
            panel = panels[split][dataset]
            require(set(panel) == set(cases), f"Check cases for {dataset}")
            for case, runs in panel.items():
                require(set(runs) == seeds, f"Missing seeds for {dataset} {case}")
                for scores in runs.values():
                    require(set(scores) == set(order[:size]), f"Check methods for {dataset} {case}")
                    require(all(math.isfinite(v) for v in scores.values()), "Non-finite score")
                    count += len(scores)
            if split == "grid":
                compare_table(
                    "luoi-crps-" + dataset, [[panel[c]["17"][m] for m in grid_order] for c in cases]
                )
            elif split == "core":
                compare_table(
                    "chinh-" + dataset,
                    [[mean(panel[c][s][m] for s in seeds) for c in cases] for m in order[:size]],
                )

    def gap(dataset, case):
        runs = panels["controlled"][dataset][case].values()
        return 100 * (mean(r["diffusion"] for r in runs) / mean(r["exact"] for r in runs) - 1)

    compare_table(
        "mo-phong-ba-lan",
        [
            [gap(dataset, f"{pattern}{rate}") for dataset in ("gaussian", "mixture", "student_t")]
            for pattern in ("entry", "block", "blackout")
            for rate in (10, 50, 90)
        ],
    )
    gaussian = evidence("gaussian_fidelity.json")["scores"]
    keys = ("mean", "variance", "lag", "same_time", "sliced_w2_sq", "block_w2_sq")
    passed = {
        "direct": 3,
        "guidance": 0,
        "prior_guidance": 0,
        "prior_repaint": 3,
        "prior_replacement": 0,
        "repaint": 3,
        "replacement": 0,
    }
    require(gaussian.keys() == passed.keys(), "Unexpected Gaussian samplers")
    for method, runs in gaussian.items():
        require(set(runs) == {"17", "29", "43"}, f"Missing Gaussian seeds for {method}")
        for panel in runs.values():
            require(set(panel) == {"entry50", "block50", "blackout50", "entry90"}, "Check Gaussian cases")
            for row in panel.values():
                require(all(math.isfinite(row[k]) for k in keys), "Non-finite Gaussian diagnostic")
                require(isinstance(row["passed"], bool), "Invalid Gaussian decision")
        require(
            sum(row["passed"] for panel in runs.values() for row in panel.values()) == passed[method],
            f"Gaussian count differs from protocol for {method}",
        )
    compare_table(
        "gaussian-dan-huong",
        [
            [gaussian["prior_guidance"][s][case][k] for k in keys]
            for case in ("entry50", "block50", "blackout50", "entry90")
            for s in ("17", "29", "43")
        ],
    )
    gas = evidence("gas_validation.json")
    require(set(gas["per_seed"]) == {"17", "29", "43", "53", "67"}, "Incomplete Gas validation")
    metrics = (
        "rms_change",
        "level",
        "span",
        "correlation",
        "validation_auc",
        "control",
        "fair_crps",
        "fair_energy",
        "mse",
        "mae",
        "coverage50",
        "coverage80",
        "coverage90",
        "width90",
        "mean_gap_pp",
    )
    compare_table(
        "pilot-tong-hop",
        [
            [
                gas["equal_weight_means"][key][arm] * (100 if key.startswith("coverage") else 1)
                for arm in ("original", "trained_matched", "trained_fine")
            ]
            for key in metrics
        ],
    )
    print(f"Validated {count} CRPS scores, 84 Gaussian checks and the five-seed Gas summary.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Write readable copies to deliverables/source")
    check_notebooks(parser.parse_args().extract)
    check_document()
    check_results()
