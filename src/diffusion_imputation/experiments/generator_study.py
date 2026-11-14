"""WP0 and WP1 only. Stop at G1 for a decision on each measured dataset."""

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from ..common import cuda_device, file_hash, require_colab, write_json
from ..evaluation.gates import CASES, CLASSICAL, gate_table
from ..evaluation.metrics import benchmark_score, fair_components
from ..models.baselines import ccr_samples, channel_covariance, classical_samples, complete_knn
from ..reporting.generator import export_gate
from ..training.components import construct
from ..training.updates import fit_updates, generate
from .generator_checks import throughput, training_capacity, wiring
from .generator_data import harness, input_arrays, protocol, validation_set


def read(path):
    return json.loads(path.read_text())


def identity(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def print_table(report):
    print("Validation fair CRPS                 entry       block    blackout")
    for name, cases in report["fair_crps"].items():
        print(f"{name:<30}" + "".join(f"{cases[key]:12.6f}" for key in CASES))
    for name, row in report["ladder"].items():
        numbers = [
            f"{case} {v['difference']:+.6f} (SE {v['paired_record_se']:.6f})"
            for case, v in row["paired"].items()
        ]
        print(f"{name} vs {row['against']}: " + ", ".join(numbers) + f". Kept: {row['kept']}.")
    for case, comparison in report["gate_cases"].items():
        print(
            f"{case}-50 vs {comparison['best_classical']}: paired difference "
            f"{comparison['difference']:+.6f}, group bootstrap 95% {comparison['group_bootstrap95']}"
        )
    print(f"G1 for {report['dataset']}: {report['verdict']}. Selected configuration: {report['selected']}.")
    print("Validation only. Review G1 before starting the next work package.")


def validation_crps(truth, mask, samples):
    results = []
    for target, visible, draws in zip(truth, mask, samples):
        missing = visible == 0
        errors, _, _ = fair_components(target[missing].astype(float), draws[:, missing].astype(float))
        results.append(errors["fair_crps"].mean())
    return float(np.mean(results))


def diagnostics(name, case, report):
    parts = []
    for key in ("gap", "distance"):
        rows = report["by_stratum"][key]["fair_crps"]
        edges = [rows[0], rows[-1]] if len(rows) > 1 else rows
        parts.append(key + " " + ", ".join(f"{v['value']}:{v['average']:.5f}" for v in edges))
    for key in ("boundary_jump", "interior_difference"):
        values = report["realism"][key]
        if values["count"]:
            parts.append(f"{key} RMS {values['generated_rms']:.5f} / real {values['real_rms']:.5f}")
    print(f"{name} {case}-50 fair CRPS {report['metrics']['fair_crps']:.6f}  " + "  ".join(parts))


def ladder(arrays, config, folder, device, limbs, hardware):
    truth, groups, cases = validation_set(arrays, config, folder, limbs)
    train = arrays["train"]
    scores = {}
    covariance = channel_covariance(train)
    draw_seed = config["validation_seed"] + 100
    batch = hardware["generation_batch"]
    draws = config["gate_draws"]

    def evaluate(name, case, predict, checkpoint=None):
        path = folder / name / f"{case}.json"
        mask, strata = cases[case]
        if path.exists():
            result = read(path)
            if result["checkpoint_sha256"] != checkpoint:
                raise ValueError(f"Unexpected checkpoint for {path}")
        else:
            started = time.monotonic()
            samples = predict()
            seconds = time.monotonic() - started
            result = benchmark_score(truth, mask, samples, groups, arrays["scale"], strata)
            result.update(method=name, case=case, generation_seconds=seconds, checkpoint_sha256=checkpoint)
            write_json(path, result)
        scores.setdefault(name, {})[case] = [row["fair_crps"] for row in result["per_record"]]
        diagnostics(name, case, result)

    for case, (mask, _) in cases.items():
        y = truth * mask
        interpolation = classical_samples("interpolation", train, y, mask)
        methods = {
            "mean": lambda: classical_samples("mean", train, y, mask),
            "knn": lambda: complete_knn(train, y, mask),
            "interpolation": lambda: interpolation,
            "ccr": lambda: ccr_samples(covariance, y, mask, interpolation),
        }
        for method in CLASSICAL:
            evaluate(method, case, methods[method])

    def validate(model, step):
        size = config["checkpoint_records"]
        values = {}
        for i, (case, (mask, _)) in enumerate(cases.items()):
            samples = generate(model, truth[:size], mask[:size], draws, batch, device, draw_seed + i)
            value = validation_crps(truth[:size], mask[:size], samples)
            baseline = np.mean(scores["interpolation"][case][:size])
            values[case] = value
            print(
                f"Update {step}  validation fair CRPS {case}-50: {value:.6f}  "
                f"interpolation {baseline:.6f}  difference {value - baseline:+.6f}",
                flush=True,
            )
        return values

    selections = {}
    if hardware["width"] != 192:
        print("R1 also reduces width to 128. The R1 contrast cannot isolate the budget change.")
    if not torch.cuda.is_bf16_supported():
        print("BF16 unavailable. Both R2 and R3 use FP32, so precision cannot be compared.")
    for rung in range(5):
        name = f"R{rung}"
        directory = folder / name
        options = dict(
            config,
            width=hardware["training"][0]["width"] if rung == 0 else hardware["width"],
            microbatch=hardware["training"][0]["microbatch"] if rung == 0 else hardware["microbatch"],
            epoch_budget=rung == 0,
            mask_source="library" if rung <= 1 else "online",
            sample_fp32=rung >= 3,
            anchored=rung == 4,
        )
        weights = (folder / "R2" if rung == 3 else directory) / "selected.pt"
        if not weights.is_file():
            if rung == 3:
                raise FileNotFoundError("R3 must reuse the R2 checkpoint.")
            print(f"Training {name} on {config['dataset']}.", flush=True)
            fit_updates(train, options, directory, device, validate)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        expected = dict(options, sample_fp32=False) if rung == 3 else options
        if state["config"] != expected or state["model"] != "diffusion":
            raise ValueError(f"Checkpoint configuration mismatch for {name}")
        model = construct("diffusion", train.shape[1:], options).to(device)
        model.load_state_dict(state["weights"])
        digest = file_hash(weights)
        selections[name] = {
            "step": state["step"],
            "checkpoint": str(weights.relative_to(folder)),
            "sha256": digest,
            "config": options,
        }
        for i, (case, (mask, _)) in enumerate(cases.items()):
            evaluate(
                name, case, partial(generate, model, truth, mask, draws, batch, device, draw_seed + i), digest
            )
        del model, state
        torch.cuda.empty_cache()
    result = gate_table(scores, groups, config)
    result.update(
        checkpoints=selections,
        hardware=hardware,
        validation_sha256=file_hash(folder / "validation.json"),
        width_changed_after_r0=hardware["width"] != 192,
        precision_contrast_available=torch.cuda.is_bf16_supported(),
    )
    write_json(folder / "g1.json", result)
    print_table(result)
    export_gate(folder, result)


def run_dataset(workspace, folder, config, checks):
    dataset = config["dataset"]
    if (folder / "g1.json").is_file():
        result = read(folder / "g1.json")
        print_table(result)
        export_gate(folder, result)
        return
    device = cuda_device()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arrays = input_arrays(workspace, dataset, config)
    train = arrays["train"]
    if not (folder / "wiring.json").exists():
        capacity = training_capacity(train, config, device)
        print(f"Wiring test on {dataset}, microbatch {capacity['microbatch']}.", flush=True)
        wiring(train, dict(config, microbatch=capacity["microbatch"]), device, folder)
    if not read(folder / "wiring.json")["passed"]:
        raise RuntimeError(f"G0 failed. Inspect {folder / 'wiring.json'} before training the ladder.")
    hardware_path = folder / "throughput.json"
    if not hardware_path.exists():
        write_json(hardware_path, throughput(train, config, device))
    hardware = read(hardware_path)
    if hardware["gpu"] != torch.cuda.get_device_name(device):
        raise RuntimeError(f"Resume on {hardware['gpu']} to keep the measured budget and sampling batch.")
    cuda_device(hardware["recommended_min_vram_gb"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(
        f"Training {hardware['training'][-1]['updates_per_second']:.2f} updates/s, "
        f"proposed final budget {hardware['final_updates']}, generation batch {hardware['generation_batch']}."
    )
    mark = checks["cohorts"][dataset].get("limbs", {}).get("mark_determined", False)
    ladder(arrays, config, folder, device, mark, hardware)


def main():
    require_colab()
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["harness", "ptbxl", "gas"])
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    config = protocol()
    directory = args.workspace / "studies" / config["study_id"] / identity(config)
    folder = directory / args.action
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Study directory: {folder}", flush=True)
    checks = directory / "harness/harness.json"
    if args.action != "harness":
        if not checks.is_file() or read(checks).get("config") != config or not read(checks)["passed"]:
            raise RuntimeError(f"Run notebook 1001 for this code release first. Missing CPU check: {checks}")
        config["dataset"] = args.action
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    log = folder / "attempts" / attempt
    write_json(
        log / "manifest.json",
        {"config": config, "python": platform.python_version(), "torch": torch.__version__},
    )
    write_json(log / "status.json", {"status": "running"})
    try:
        if args.action == "harness":
            harness(args.workspace, folder, config)
        else:
            run_dataset(args.workspace, folder, config, read(checks))
    except BaseException as error:
        write_json(log / "status.json", {"status": "stopped", "error": str(error)})
        raise
    write_json(log / "status.json", {"status": "complete"})
    print(f"Results: {checks if args.action == 'harness' else folder / 'g1.json'}", flush=True)


if __name__ == "__main__":
    main()
