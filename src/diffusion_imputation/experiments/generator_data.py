"""Input isolation and CPU checks for the validation-only study."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..common import file_hash, require_complete, source_hash, write_json
from ..data.cohorts import controlled_records
from ..data.masks import benchmark_masks
from ..evaluation.gates import CASES
from ..evaluation.metrics import benchmark_score, position_strata
from ..models.baselines import lead_residuals
from ..models.oracle import ControlledOracle

ROOT = Path(__file__).resolve().parents[3]


def protocol():
    path = ROOT / "configs/generator/protocol.json"
    reference = ROOT / "configs/generator/reference.json"
    config = json.loads(reference.read_text())
    config.update(json.loads(path.read_text()))
    config["source_sha256"] = source_hash()
    config["protocol_sha256"] = file_hash(path)
    config["reference_sha256"] = file_hash(reference)
    config["tests_sha256"] = file_hash(ROOT / "tests/colab/test_generator.py")
    return config


def input_arrays(workspace, dataset, config):
    pin = config["cohorts"][dataset]
    root = workspace / "studies/stage1-confirmatory-v1/jobs" / f"{dataset}-s17-entry-r10/prepare"
    run = root / pin["prepare"]
    if not (run / "cohort.npz").is_file():
        raise FileNotFoundError(f"Restore the verified {dataset} input on Drive: {run / 'cohort.npz'}")
    require_complete(run, "prepare")
    meta = json.loads((run / "cohort.json").read_text())
    if (
        meta["config"]["dataset"] != dataset
        or meta["config"]["cohort_limit"] is not None
        or not meta["complete_values_verified"]
        or meta["normalization_fit"] != "train_only"
        or meta["cohort_sha256"] != pin["sha256"]
        or meta["shape"] != pin["shape"]
    ):
        raise ValueError(f"Unexpected cohort specification in {run}")
    print(f"Verifying the {dataset} archive. Only train and validation arrays will be opened.", flush=True)
    if file_hash(run / "cohort.npz") != pin["sha256"]:
        raise ValueError(f"Incorrect cohort checksum in {run}")
    allowed = ("train", "validation", "train_groups", "validation_groups", "mean", "scale")
    with np.load(run / "cohort.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in allowed}
    for split in ("train", "validation"):
        values = arrays[split]
        groups = arrays[split + "_groups"]
        if (
            not np.isfinite(values).all()
            or list(values.shape[1:]) != pin["shape"]
            or len(values) != len(groups)
            or len(values) != meta["counts"][split]
        ):
            raise ValueError(f"Invalid {dataset} {split} data")
    if set(arrays["train_groups"]) & set(arrays["validation_groups"]):
        raise ValueError("Training and validation groups overlap")
    if not np.all(arrays["scale"] > 0):
        raise ValueError("Invalid training scales")
    return arrays


def exact_check(config):
    shape = (512, 4, 64)
    rng = np.random.default_rng(config["seed"])
    truth = controlled_records(rng, shape, "gaussian", 0.0)
    mask = benchmark_masks(shape, "entry", 0.5, config["mask_seed"])
    scale = np.ones((1, 4, 1))
    oracle = ControlledOracle("gaussian", np.zeros_like(scale), scale, shape[1:], config["seed"] + 1)
    samples = oracle.sample(truth * mask, mask, config["harness_draws"])
    row = benchmark_score(truth, mask, samples, np.arange(len(truth)), scale, position_strata(mask))
    metrics = row["metrics"]
    limits = {"fair_mse": (0.52, 0.03), "fair_crps": (0.40, 0.02), "coverage90": (0.90, 0.02)}
    checks = {key: abs(metrics[key] - ref) <= tolerance for key, (ref, tolerance) in limits.items()}
    print("Legacy Gaussian, exact conditional sampler, K=39")
    for key, (ref, tolerance) in limits.items():
        print(f"{key}: {metrics[key]:.5f}  expected {ref:.2f} +/- {tolerance:.2f}")
    return {"method": "exact", "distribution": "gaussian", "time_rho": 0.0, "checks": checks, **row}


def harness(workspace, folder, config):
    exact = exact_check(config)
    write_json(folder / "exact.json", exact)
    if not all(exact["checks"].values()):
        raise RuntimeError("The exact Gaussian check failed. Do not start GPU training.")
    rho = config["time_rho"]
    for kind in ("gaussian", "mixture", "student_t"):
        shape = (32, 4, 64)
        truth = controlled_records(np.random.default_rng(config["seed"]), shape, kind, rho)
        mask = benchmark_masks(shape, "block", 0.5, config["mask_seed"])
        scale = np.ones((1, 4, 1))
        oracle = ControlledOracle(kind, np.zeros_like(scale), scale, shape[1:], config["seed"] + 1, rho)
        samples = oracle.sample(truth * mask, mask, config["harness_draws"])
        row = benchmark_score(truth, mask, samples, np.arange(len(truth)), scale, position_strata(mask))
        row.update(method="exact", distribution=kind, time_rho=rho, role="harness_only")
        write_json(folder / f"ar1_{kind}.json", row)
    summary = {}
    for dataset in config["cohorts"]:
        arrays = input_arrays(workspace, dataset, config)
        row = {key: len(arrays[key]) for key in ("train", "validation")}
        if dataset == "ptbxl":
            row["limbs"] = lead_residuals(
                arrays["train"], arrays["mean"], arrays["scale"], config["lead_tolerance"]
            )
            print(f"PTB-XL lead residuals relative to training SD: {row['limbs']['relative_rmse']}")
        row["sha256"] = config["cohorts"][dataset]["sha256"]
        summary[dataset] = row
        del arrays
    write_json(folder / "harness.json", {"config": config, "cohorts": summary, "passed": True})
    print("CPU checks passed. Run the two dataset notebooks in separate GPU sessions.")


def validation_set(arrays, config, folder, mark_limbs):
    rng = np.random.default_rng(config["validation_seed"])
    indices = rng.choice(len(arrays["validation"]), size=config["validation_records"], replace=False)
    truth = arrays["validation"][indices]
    groups = arrays["validation_groups"][indices]
    cases = {}
    manifest = {"indices": indices.tolist(), "groups": groups.tolist(), "cases": {}}
    for i, case in enumerate(CASES):
        seed = config["mask_seed"] + i
        mask = benchmark_masks(truth.shape, case, 0.5, seed)
        strata = position_strata(mask, mark_limbs)
        path = folder / f"{case}_positions.npz"
        if not path.is_file():
            np.savez_compressed(path, observed=mask.astype(bool), **strata)
        manifest["cases"][case] = {
            "seed": seed,
            "mask_sha256": hashlib.sha256(mask.astype(bool).tobytes()).hexdigest(),
            "missing_fraction": float(1 - mask.mean()),
            "positions_sha256": file_hash(path),
        }
        cases[case] = (mask, strata)
    path = folder / "validation.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("The validation subset or mask hashes changed. Do not reuse these scores.")
    write_json(path, manifest)
    return truth, groups, cases
