"""WP1.3. Gas validation, with the conditioning change measured separately. Stop at G1."""

import copy
import json
import math
import sys
import time
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from diffusion_imputation.common import (
    file_hash,
    require_colab,
    write_json,
)
from diffusion_imputation.data.masks import online_masks
from diffusion_imputation.evaluation.gates import CASES, CLASSICAL, contrast, gate_table
from diffusion_imputation.evaluation.metrics import benchmark_score
from diffusion_imputation.experiments.generator_data import (
    input_arrays,
    protocol,
    validation_set,
)
from diffusion_imputation.experiments.generator_study import (
    diagnostics,
    identity,
    print_table,
    validation_crps,
)
from diffusion_imputation.models.baselines import (
    ccr_samples,
    channel_covariance,
    classical_samples,
    complete_knn,
)
from diffusion_imputation.models.diffusion import (
    VelocityNet,
    fit_anchor_scale,
    interpolate,
)
from diffusion_imputation.reporting.generator import export_gate
from diffusion_imputation.training.components import atomic_checkpoint, training_masks
from diffusion_imputation.training.components import construct as base_construct
from diffusion_imputation.training.updates import generate, learning_rate, templates
from torch.nn import functional as F

STUDY = "a56f4acf7c2224f11d5b8f64d5701c360ed5637080f36a85ef5d9c90f31025b4"
DRIVE = Path("/content/drive/MyDrive/DACN_missing_data")


def read(path):
    check(
        path.is_file(),
        f"Missing {path}. Mount the same Drive account as the original G0 runs.",
    )
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


PARENT_ID = "adb485fd2a8bf5d801d15eb08b23225eabba4dfeb11dfe4faa94864537fc4e80"
ROOT = DRIVE / "studies/wp1-ladder-v1"
G0_RUNS = {
    "gas": (
        "wp1-g0-context-v1",
        "75869be9741c95b4b0f112cbd735897e2a30313bcee27a8cb8ef68007fe19b12",
        "5c5a22faa9ade251ed6cce72059729274dce59312d2ff13639a48258b4428fc0",
        "context",
    ),
}

NINE_ID = "46089124ac4da21a0eea18f2e30f6db33b3cffbca273acf00e76354d55f8e9bb"
NINE_CODE = "7d6cdfbdc743dbf9118b446645aeab5117e2f8e2424bd9b4c378d158af9eafca"
TIMING = DRIVE / "studies/wp1-throughput-v1/gas" / NINE_ID


def verify_run(name, cfg):
    subdir, run_id, source, key = G0_RUNS[name]
    folder = DRIVE / "studies" / subdir / name / run_id
    desc = read(folder / "manifest.json")
    report = read(folder / "comparison.json")
    status = read(folder / "status.json")
    info = report[key]
    check(
        identity(desc) == run_id
        and desc["source"] == source
        and desc["release"] == STUDY
        and desc["dataset"] == name
        and report["dataset"] == name
        and report["design"] == desc
        and status["status"] == "complete"
        and desc["parent"] == PARENT_ID,
        f"The saved {name} G0 run does not match the expected release.",
    )
    check(
        desc["seed"] == 17
        and desc["probe_seed"] == 117
        and desc["sample_seed"] == 217
        and desc["mask_seed"] == 1729
        and desc["training_autocast"] is False
        and info["updates"] == desc["updates"] == 2000
        and info["draws"] == desc["draws"] == 19
        and info["pattern"] == "one shared blackout-50 mask"
        and len(set(info["train_indices"])) == 64,
        "Unexpected G0 measurement settings.",
    )
    check(
        info["initial_loss"] > 0
        and 0 <= info["final_loss"] < info["initial_loss"] * 0.01
        and math.isclose(info["loss_ratio"], info["final_loss"] / info["initial_loss"])
        and 0 <= info["ensemble_mean_mse"] < info["interpolation_mse"]
        and info["passed"] is True,
        "Both training criteria must hold on the same run.",
    )
    check(
        len(report["by_record"]) == 64
        and [r["index"] for r in report["by_record"]] == info["train_indices"],
        "The saved record order changed.",
    )
    for label, field in [
        ("mse", "ensemble_mean_mse"),
        ("interpolation", "interpolation_mse"),
    ]:
        check(
            math.isclose(
                float(np.mean([r[label] for r in report["by_record"]])),
                info[field],
                rel_tol=2e-5,
                abs_tol=1e-10,
            ),
            "The 64-record average does not match the saved MSE.",
        )
    path = folder / "wiring_last.pt"
    check(
        path.is_file() and file_hash(path) == report["checkpoint_sha256"],
        "Missing or changed G0 checkpoint.",
    )
    check(
        cfg["cohorts"][name]["sha256"] == report["inputs"]["train_archive_sha256"],
        "Training archive mismatch.",
    )
    return folder, report, key


def context(observed, mask):
    visible = mask.bool()
    known = torch.where(visible, observed, 0.0)
    estimate, _ = interpolate(known, mask)
    return torch.where(visible, known, estimate)


class ContextVelocityNet(VelocityNet):
    def forward(self, noisy, observed, mask, t):
        inputs = torch.stack([noisy * (1 - mask), context(observed, mask), mask], dim=2)
        inputs = F.pad(inputs, (0, (-self.length) % self.patch))
        batch, channels, _, length = inputs.shape
        inputs = inputs.reshape(batch, channels, 3, length // self.patch, self.patch)
        tokens = self.input(inputs.permute(0, 1, 3, 2, 4).flatten(-2))
        frequency = torch.exp(
            -math.log(10000.0)
            * torch.arange(self.width // 2, device=t.device)
            / (self.width // 2 - 1)
        )
        angles = 1000 * t[:, None] * frequency
        time = self.time(torch.cat([angles.sin(), angles.cos()], -1))
        value = tokens + self.channel + self.position + time[:, None, None]
        for layer in self.layers:
            value = layer(value)
        return self.output(value).flatten(-2)[..., : self.length]


def train_step(model, optimizer, x, mask, microbatch, averaged=None, decay=0.999):
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=x.device)
    count = (1 - mask).sum().clamp_min(1)
    for batch, m in zip(x.split(microbatch), mask.split(microbatch)):
        with torch.autocast("cuda", enabled=False):
            loss = model.loss(batch, m) * ((1 - m).sum() / count)
        loss.backward()
        total += loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if averaged is not None:
        with torch.no_grad():
            for target, source in zip(averaged.parameters(), model.parameters()):
                target.lerp_(source, 1 - decay)
    return total


def construct(name, shape, config):
    model = base_construct(name, shape, config)
    if config["use_context"]:
        with torch.random.fork_rng(devices=[]):
            network = ContextVelocityNet(
                *shape,
                config["width"],
                config["layers"],
                config["heads"],
                config["patch_size"],
            )
        network.load_state_dict(model.network.state_dict(), strict=True)
        model.network = network
    return model


def fit_updates(train, config, directory, device, validate, name="diffusion"):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "last.pt"
    best_path = directory / "selected.pt"
    torch.manual_seed(config["seed"])
    shape = train.shape[1:]
    model = construct(name, shape, config).to(device)
    old_budget = config["epoch_budget"]
    library = (
        templates(shape, config, device) if config["mask_source"] == "library" else None
    )

    def draw(x):
        p = config["unconditional_probability"]
        return online_masks(x, p) if library is None else training_masks(x, library, p)

    state = (
        torch.load(path, map_location="cpu", weights_only=True)
        if path.is_file()
        else None
    )
    if state is not None and (state["config"] != config or state["model"] != name):
        raise ValueError(f"Checkpoint lineage mismatch in {directory}")
    if config["anchored"] and name == "diffusion" and state is None:
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(config["seed"] + 1001)
            scale, counts = fit_anchor_scale(train, device, config["batch_size"], draw)
        model.anchor_scale.copy_(scale)
        write_json(
            directory / "anchor.json",
            {"rms": scale.tolist(), "counts": counts.tolist()},
        )
    averaged = None if old_budget else copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    batch = config["effective_batch_size"] if old_budget else config["batch_size"]
    steps = math.ceil(len(train) / batch)
    limit = config["epochs"] * steps if old_budget else config["updates"]
    start, best, history, selected = 0, math.inf, [], None
    if state:
        model.load_state_dict(state["weights"])
        if averaged is not None:
            averaged.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, history, selected = (
            state[key] for key in ("step", "best", "history", "selected")
        )
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        print(f"Resuming {directory.name} after update {start}.", flush=True)
    started = time.monotonic()
    order = None
    records = torch.Generator()
    for step in range(start + 1, limit + 1):
        if old_budget:
            epoch, position = divmod(step - 1, steps)
            if position == 0 or order is None:
                order = np.random.default_rng(config["seed"] + epoch).permutation(
                    len(train)
                )
            indices = order[position * batch : (position + 1) * batch]
        else:
            records.manual_seed(config["seed"] + step)
            indices = torch.randint(len(train), (batch,), generator=records).numpy()
            optimizer.param_groups[0]["lr"] = learning_rate(step, config)
        x = torch.as_tensor(train[indices], device=device)
        model.train()
        # Pair data and mask streams across regression and diffusion, independently of noise draws.
        torch.cuda.manual_seed(config["seed"] + 10_000_000 + step)
        mask = draw(x)
        torch.cuda.manual_seed(config["seed"] + 20_000_000 + step)
        loss = train_step(
            model,
            optimizer,
            x,
            mask,
            config["microbatch"],
            averaged,
            config["ema_decay"],
        )
        interval = 10 * steps if old_budget else config["checkpoint_interval"]
        if step % 250 == 0 or step == 1:
            pace = (step - start) / (time.monotonic() - started)
            print(
                f"{directory.name} {step}/{limit} loss {loss.item():.6f}  {pace:.2f} updates/s",
                flush=True,
            )
        if step % interval and step != limit:
            continue
        estimator = model if averaged is None else averaged
        metrics = validate(estimator, step)
        score = float(np.mean(list(metrics.values())))
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite validation score")
        history.append({"step": step, "fair_crps": metrics, "score": score})
        if score < best:
            best = score
            selected = {
                "weights": {
                    key: value.detach().cpu().clone()
                    for key, value in estimator.state_dict().items()
                },
                "config": config,
                "model": name,
                "step": step,
                "score": score,
            }
        atomic_checkpoint(
            path,
            {
                "config": config,
                "model": name,
                "step": step,
                "history": history,
                "best": best,
                "weights": model.state_dict(),
                "ema": None if averaged is None else averaged.state_dict(),
                "optimizer": optimizer.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
                "selected": selected,
            },
        )
        write_json(directory / "history.json", history)
    write_json(directory / "history.json", history)
    atomic_checkpoint(best_path, selected)
    return best_path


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
        print(
            f"{name} | {case}-50 | {'Reading saved scores' if path.exists() else 'Scoring'} {len(truth)} validation records.",
            flush=True,
        )
        if path.exists():
            result = read(path)
            if result["checkpoint_sha256"] != checkpoint:
                raise ValueError(f"Unexpected checkpoint for {path}")
        else:
            started = time.monotonic()
            samples = predict()
            seconds = time.monotonic() - started
            result = benchmark_score(
                truth, mask, samples, groups, arrays["scale"], strata
            )
            result.update(
                method=name,
                case=case,
                generation_seconds=seconds,
                checkpoint_sha256=checkpoint,
            )
            write_json(path, result)
        check(
            result["method"] == name
            and result["case"] == case
            and len(result["per_record"]) == len(truth) == result["records"]
            and result["draws"] == (draws if checkpoint else 1),
            f"Unexpected saved scores in {path}",
        )
        scores.setdefault(name, {})[case] = [
            row["fair_crps"] for row in result["per_record"]
        ]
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
            samples = generate(
                model, truth[:size], mask[:size], draws, batch, device, draw_seed + i
            )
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
    for name, rung in (
        ("R0_raw", 0),
        ("R0", 0),
        ("R1", 1),
        ("R2", 2),
        ("R3", 3),
        ("R4", 4),
    ):
        directory = folder / name
        options = dict(
            config,
            use_context=name != "R0_raw",
            width=hardware["training"][0]["width"] if rung == 0 else hardware["width"],
            microbatch=hardware["training"][0]["microbatch"]
            if rung == 0
            else hardware["microbatch"],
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
        history = read(weights.parent / "history.json")
        expected_steps = (
            config["epochs"] * math.ceil(len(train) / config["effective_batch_size"])
            if rung == 0
            else config["updates"]
        )
        check(
            history and history[-1]["step"] == expected_steps,
            f"Incomplete training history for {name}.",
        )
        state = torch.load(weights, map_location="cpu", weights_only=True)
        best = min(history, key=lambda row: row["score"])
        check(
            best["step"] == state["step"] and best["score"] == state["score"],
            f"Checkpoint selection changed for {name}.",
        )
        print(
            f"{name} | Selected step {state['step']} of {expected_steps}. Sampling in {'FP32' if options['sample_fp32'] else 'BF16 autocast'}.",
            flush=True,
        )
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
                name,
                case,
                partial(
                    generate, model, truth, mask, draws, batch, device, draw_seed + i
                ),
                digest,
            )
        del model, state
        torch.cuda.empty_cache()
    result = gate_table(scores, groups, config)
    check(
        selections["R2"]["sha256"] == selections["R3"]["sha256"],
        "R3 did not reuse the R2 weights.",
    )
    paired = {
        case: contrast(
            scores["R0"][case],
            scores["R0_raw"][case],
            groups,
            config["bootstrap_repeats"],
            config["validation_seed"],
        )
        for case in CASES
    }
    for case, pair in paired.items():
        print(
            f"R0 minus R0_raw | {case}-50: {pair['difference']:+.7f} (paired SE {pair['paired_record_se']:.7f})."
        )
    result.update(
        input_contrast={"left": "R0", "right": "R0_raw", "paired": paired},
        study=read(folder / "manifest.json"),
        protocol_notes=[
            "R0_raw uses the original zero-filled conditioning channel under matched FP32 training. It is a diagnostic reference, excluded from selection.",
            "R0 uses the same epoch budget and interpolated conditioning from 05. R0 through R4 retain this input and FP32 training.",
            "R1, R2 and R4 each use 12,000 updates. R3 rescores the selected R2 weights in FP32.",
            "Changes are cumulative. The keep rule uses the incumbent. Adjacent contrasts are recorded separately.",
            "One seed on validation. The 32 checkpoint-selection records are part of the 256 validation records. G1 is a screen, not a test estimate.",
        ],
        checkpoints=selections,
        hardware=hardware,
        validation_sha256=file_hash(folder / "validation.json"),
        width_changed_after_r0=hardware["width"] != 192,
        precision_contrast_available=torch.cuda.is_bf16_supported(),
    )
    write_json(folder / "g1.json", result)
    print_table(result)
    export_gate(folder, result)
    return result


def measured_profile(source, report, key, device):
    spec = read(TIMING / "manifest.json")
    status = read(TIMING / "status.json")
    result = read(TIMING / "throughput.json")
    check(
        identity(spec) == NINE_ID
        and spec["release"] == STUDY
        and spec["source"] == NINE_CODE
        and spec["parent_id"] == source.name
        and spec["parent_scores"] == file_hash(source / "comparison.json")
        and spec["parent_checkpoint"] == report["checkpoint_sha256"]
        and status["status"] == "complete"
        and status["report_sha256"] == file_hash(TIMING / "throughput.json")
        and result["design"] == spec
        and result["g0"] == report[key],
        "Notebook 09 does not match the completed Gas check from 05.",
    )
    hw = result["candidate"]
    row = hw["training"][0]
    check(
        hw["gpu"] == torch.cuda.get_device_name(device),
        f"Use the G4 runtime measured in 09: {hw['gpu']}.",
    )
    check(
        hw["dataset"] == "gas"
        and hw["profile"] == "candidate"
        and hw["width"] == row["width"] == 192
        and hw["microbatch"] == row["microbatch"] == 64
        and hw["draws"] == 19
        and hw["generation_batch"] == 4
        and hw["final_updates"]
        == min(40000, int(row["updates_per_second"] * 4500))
        == 40000
        and hw["measured_width_matches_candidate_g0"]
        and torch.cuda.get_device_properties(device).total_memory
        >= hw["recommended_min_vram_gb"] * 1e9,
        "The saved timing profile does not support this Gas configuration.",
    )
    return hw


def validate_bundle(folder):
    path = folder / "g1_gas.zip"
    with ZipFile(path) as bundle:
        entries = set(bundle.namelist())
        required = {
            "ladder.csv",
            "g1.json",
            "throughput.json",
            "wiring.json",
            "R4/anchor.json",
        }
        required.update(
            f"{m}/{case}.json"
            for m in (*CLASSICAL, "R0_raw", "R0", "R1", "R2", "R3", "R4")
            for case in CASES
        )
        check(
            required <= entries and bundle.testzip() is None,
            "The validation export is incomplete.",
        )
        check(
            bundle.read("g1.json") == (folder / "g1.json").read_bytes(),
            "The exported G1 table changed.",
        )
    return file_hash(path)


def main(name):
    require_colab()
    check(
        name == "gas" and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "Run 11 on the G4 runtime measured in 09.",
    )
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = protocol()
    check(
        identity(cfg) == STUDY
        and cfg["gate_draws"] == 19
        and cfg["validation_records"] == 256
        and cfg["updates"] == 12000
        and cfg["epochs"] == 150
        and cfg["checkpoint_records"] == 32,
        "Unexpected WP1 source or protocol.",
    )
    checks = read(DRIVE / "studies" / cfg["study_id"] / STUDY / "harness/harness.json")
    check(
        checks["passed"]
        and checks["config"] == cfg
        and checks["cohorts"][name]["sha256"] == cfg["cohorts"][name]["sha256"],
        "The CPU check does not match this release.",
    )
    source, report, key = verify_run(name, cfg)
    hw = measured_profile(source, report, key, device)
    design = {
        "dataset": name,
        "source": file_hash(Path(__file__)),
        "release": STUDY,
        "parent_id": source.name,
        "parent_scores": file_hash(source / "comparison.json"),
        "parent_checkpoint": report["checkpoint_sha256"],
        "timing_id": NINE_ID,
        "timing_scores": file_hash(TIMING / "throughput.json"),
        "gpu": hw["gpu"],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "seed": cfg["seed"],
        "selection": ["R0", "R1", "R2", "R3", "R4"],
        "input_control": "R0_raw",
        "context": key,
        "training_precision": "FP32",
        "scope": "Gas validation only. Stop at G1.",
    }
    folder = ROOT / name / identity(design)
    folder.mkdir(parents=True, exist_ok=True)
    print(f"WP1.3 | Gas | {hw['gpu']}\nStudy: {folder}", flush=True)
    print(
        "Verified the CPU checks, Gas G0 from 05 and throughput from 09. No G0 weights are used for training.",
        flush=True,
    )
    spec = folder / "manifest.json"
    status = folder / "status.json"
    if not spec.exists():
        write_json(spec, design)
    check(read(spec) == design, "The run manifest changed.")
    if status.is_file() and read(status)["status"] == "complete":
        check(
            read(status)["bundle_sha256"] == validate_bundle(folder),
            "The completed bundle has changed.",
        )
        print_table(read(folder / "g1.json"))
        print(f"Completed validation bundle: {folder / 'g1_gas.zip'}")
        return
    write_json(status, {"status": "running"})
    try:
        arrays = input_arrays(DRIVE, name, cfg)
        config = dict(cfg, dataset=name)
        for split in ("train", "validation"):
            check(
                len(arrays[split]) == checks["cohorts"][name][split],
                f"The {split} count differs from the CPU check.",
            )
        print(
            f"Records: {len(arrays['train']):,} training, {cfg['validation_records']} validation. Three 50% masks, {cfg['gate_draws']} draws, generation batch {hw['generation_batch']}."
        )
        print(
            "R0_raw and R0 use 150 epochs each. R1, R2 and R4 use 12,000 updates each. R3 reuses R2 weights."
        )
        print(
            "The 40,000-update budget applies only to later training. Test data remain closed.",
            flush=True,
        )
        write_json(folder / "throughput.json", hw)
        write_json(
            folder / "wiring.json",
            {k: v for k, v in report[key].items() if k != "train_indices"},
        )
        result = ladder(arrays, config, folder, device, False, hw)
        digest = validate_bundle(folder)
    except BaseException as exc:
        write_json(status, {"status": "stopped", "reason": str(exc)})
        raise
    write_json(
        status,
        {
            "status": "complete",
            "bundle_sha256": digest,
            "verdict": result["verdict"],
            "selected": result["selected"],
        },
    )
    print(f"Verified validation bundle: {folder / 'g1_gas.zip'}", flush=True)
    print(
        "Stopped at G1. No final training, test evaluation or MNAR study was started."
    )


if __name__ == "__main__":
    main(sys.argv[1])
