"""WP1.3. PTB-XL validation on two independent workers. Stop at G1."""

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
from diffusion_imputation.training.updates import (
    generate,
    learning_rate,
    templates,
)
from diffusion_imputation.training.updates import (
    train_step as reference_step,
)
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
SEVEN_ID = "7ba616965548f574ad60c75a6055689e2f192208b5f1967ac3bf4eb6d0f0fe2b"
SEVEN_CODE = "0523a5cc58a8303558513f323e7b4b3fb7f8b7f1fe66318ecee4102bfe511f67"
SEVEN = DRIVE / "studies/wp1-g0-precondition-v1/ptbxl" / SEVEN_ID
EIGHT_ID = "3c0bcf69e0331bfb10eec86fe8a0fe9defc42f21279cf9a70513db6c2255509e"
EIGHT_CODE = "7d6cdfbdc743dbf9118b446645aeab5117e2f8e2424bd9b4c378d158af9eafca"
EIGHT = DRIVE / "studies/wp1-throughput-v1/ptbxl" / EIGHT_ID
HIDDEN = 384
EMA_RATE = 0.02
VAR_FLOOR = 1e-6
STRATA = 4


TEN_CODE = "1c2edb88b7c0cb4871e6b7138ce65a032ba1b695581e235b4d6752ddd39a1eb9"
TEN_ID = "71f0a8d7877dc1462b9273f1cdab8de77a90594f68a0ba463b7b08cb83c38dec"
PARTS = {"12A": {"R0_raw": 0, "R0": 0}, "12B": {"R1": 1, "R2": 2, "R3": 3, "R4": 4}}


def verify_width():
    seven = read(SEVEN / "comparison.json")
    desc = read(SEVEN / "manifest.json")
    score = seven["preconditioned"]
    check(
        identity(desc) == SEVEN_ID
        and desc["source"] == SEVEN_CODE
        and desc["release"] == STUDY
        and desc["parent"] == PARENT_ID
        and seven["design"] == desc
        and seven["dataset"] == "ptbxl"
        and read(SEVEN / "status.json")["status"] == "complete",
        "Notebook 07 does not match the expected completed run.",
    )
    check(
        score["passed"]
        and score["updates"] == 2000
        and score["draws"] == 19
        and 0 <= score["final_loss"] < 0.01 * score["initial_loss"]
        and 0 <= score["ensemble_mean_mse"] < score["interpolation_mse"]
        and math.isclose(
            score["loss_ratio"], score["final_loss"] / score["initial_loss"]
        )
        and desc["microbatch"] == 256
        and desc["draws_per_record_per_update"] == 4
        and desc["variance_ema_rate"] == EMA_RATE
        and desc["variance_floor"] == VAR_FLOOR
        and desc["location_width"] == HIDDEN
        and desc["seed"] == 17
        and desc["probe_seed"] == 117
        and desc["sample_seed"] == 217
        and desc["mask_seed"] == 1729,
        "Unexpected width-192 training protocol or scores.",
    )
    measured = read(EIGHT / "throughput.json")
    timing = read(EIGHT / "manifest.json")
    state = read(EIGHT / "status.json")
    check(
        identity(timing) == EIGHT_ID
        and timing["source"] == EIGHT_CODE
        and timing["release"] == STUDY
        and timing["parent_id"] == SEVEN_ID
        and timing["parent_scores"] == file_hash(SEVEN / "comparison.json")
        and timing["parent_checkpoint"] == seven["checkpoint_sha256"]
        and measured["g0"] == score
        and measured["design"] == timing
        and measured["dataset"] == "ptbxl"
        and state["status"] == "complete"
        and state["report_sha256"] == file_hash(EIGHT / "throughput.json"),
        "Notebook 08 did not time this PTB-XL candidate.",
    )
    c = measured["candidate"]
    check(
        c["width"] == 128
        and [r["width"] for r in c["training"]] == [192, 128]
        and c["training"][0]["proposed_updates"] < 20000
        and c["microbatch"] == 256
        and c["final_updates"]
        == min(40000, int(c["training"][-1]["updates_per_second"] * 4500)),
        "The throughput report does not support the width change.",
    )
    return seven, c


def passed_width(cfg, device):
    seven, hw = verify_width()
    check(
        hw["gpu"] == torch.cuda.get_device_name(device)
        and hw["generation_batch"] == 2
        and hw["draws"] == 19
        and hw["width"] == 128,
        "Use the G4 measured in 08 with the saved PTB-XL profile.",
    )
    check(
        torch.cuda.get_device_properties(device).total_memory / 1e9
        >= hw["recommended_min_vram_gb"],
        "Insufficient device memory for the measured profile.",
    )
    parent = DRIVE / "studies/wp1-g0-width128-v1/ptbxl"
    source = parent / TEN_ID
    desc = read(source / "manifest.json")
    check(
        desc["source"] == TEN_CODE
        and desc["release"] == STUDY
        and desc["timing_id"] == EIGHT_ID
        and desc["reference_id"] == SEVEN_ID
        and desc["gpu"] == hw["gpu"]
        and desc["torch"] == str(torch.__version__)
        and desc["cuda"] == torch.version.cuda,
        "Use the same Colab environment as the completed notebook 10.",
    )
    check(
        identity(desc) == source.name
        and desc["timing_scores"] == file_hash(EIGHT / "throughput.json")
        and desc["reference_scores"] == file_hash(SEVEN / "comparison.json")
        and desc["parent"] == PARENT_ID
        and desc["dataset"] == "ptbxl",
        "Unexpected input records for 10.",
    )
    check(
        read(source / "status.json")["status"] == "complete",
        "Notebook 10 is incomplete. Wait for the saved comparison.",
    )
    report = read(source / "comparison.json")
    info = report["width_128"]
    check(
        report["design"] == desc
        and report["dataset"] == "ptbxl"
        and report["preconditioned"] == info
        and report["width_192"] == seven["preconditioned"]
        and report["control_checkpoint_sha256"] == seven["checkpoint_sha256"]
        and file_hash(source / "wiring_last.pt") == report["checkpoint_sha256"]
        and file_hash(source / "width128_experiment.py") == TEN_CODE,
        "Notebook 10 weights, source or parent comparison changed.",
    )
    check(
        desc["width"] == 128
        and desc["location_width"] == HIDDEN
        and desc["microbatch"] == 256
        and desc["draws_per_record_per_update"] == STRATA
        and desc["variance_ema_rate"] == EMA_RATE
        and desc["variance_floor"] == VAR_FLOOR
        and desc["location_initialization_seed"] == 19017
        and desc["training_autocast"] is False
        and desc["seed"] == 17
        and desc["probe_seed"] == 117
        and desc["sample_seed"] == 217
        and desc["mask_seed"] == 1729
        and desc["records"] == 64,
        "Unexpected width-128 training protocol.",
    )
    check(
        info["updates"] == 2000
        and info["draws"] == 19
        and info["train_indices"] == seven["preconditioned"]["train_indices"]
        and len(set(info["train_indices"])) == 64
        and info["pattern"] == "one shared blackout-50 mask"
        and report["inputs"]["train_archive_sha256"]
        == cfg["cohorts"]["ptbxl"]["sha256"],
        "The G0 records, mask or archive changed.",
    )
    check(
        info["passed"] is True
        and 0 <= info["final_loss"] < 0.01 * info["initial_loss"]
        and 0 <= info["ensemble_mean_mse"] < info["interpolation_mse"]
        and math.isclose(info["loss_ratio"], info["final_loss"] / info["initial_loss"]),
        "Notebook 10 failed G0 at width 128. No ladder training or validation was started.",
    )
    check(
        [r["index"] for r in report["by_record"]] == info["train_indices"]
        and all(
            math.isclose(
                float(np.mean([r[k] for r in report["by_record"]])),
                info[j],
                rel_tol=2e-5,
                abs_tol=1e-10,
            )
            for k, j in (
                ("mse", "ensemble_mean_mse"),
                ("interpolation", "interpolation_mse"),
            )
        ),
        "The G0 record scores are inconsistent.",
    )
    return source, report, hw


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


class SignalBranch(torch.nn.Module):
    """Predict a location from visible ECG patches alone, without record identifiers."""

    def __init__(self, channels, length, patch):
        super().__init__()
        self.patch = patch
        self.proj = torch.nn.Sequential(
            torch.nn.Linear(3 * channels * math.ceil(length / patch), HIDDEN),
            torch.nn.LayerNorm(HIDDEN),
            torch.nn.SiLU(),
            torch.nn.Linear(HIDDEN, channels * length, bias=False),
        )
        torch.nn.init.zeros_(self.proj[-1].weight)

    def forward(self, y, m):
        known = torch.where(m.bool(), y, 0.0)
        size = (-y.shape[-1]) % self.patch
        values = F.pad(known, (0, size)).unflatten(-1, (-1, self.patch))
        count = F.pad(m, (0, size)).unflatten(-1, (-1, self.patch)).sum(-1)
        mean = values.sum(-1) / count.clamp_min(1)
        rms = (values.square().sum(-1) / count.clamp_min(1)).sqrt()
        features = torch.stack((mean, rms, count / self.patch), dim=-1).flatten(1)
        prediction = self.proj(features).reshape_as(y)
        has_context = m.bool().any((1, 2), keepdim=True)
        return torch.where(has_context & ~m.bool(), prediction, 0.0)


class ConditionalVelocity(torch.nn.Module):
    """Use a linear velocity estimate plus a learned correction in normalized coordinates."""

    def __init__(self, core, model, shape):
        super().__init__()
        self.core = core
        self.location = SignalBranch(*shape, core.patch)
        self.register_buffer("alpha", model.alpha.detach().clone())
        self.register_buffer("sigma", model.sigma.detach().clone())
        self.register_buffer("residual_mse", torch.ones(1, shape[0], 1))
        self.correction = True

    @property
    def output(self):
        return self.core.output

    @torch.no_grad()
    def update_scale(self, x, m):
        # The next update uses one running statistic per lead. No record-level state is kept.
        active = (1 - m) * m.bool().any((1, 2), keepdim=True)
        count = active.sum((0, 2), keepdim=True)
        err = (x - self.location(x, m)).square()
        mean = (active * err).sum((0, 2), keepdim=True) / count.clamp_min(1)
        new = torch.where(count > 0, mean, self.residual_mse)
        self.residual_mse.lerp_(new, EMA_RATE).clamp_min_(VAR_FLOOR)

    def forward(self, noisy, observed, mask, t):
        k = torch.round(t * (len(self.alpha) - 1)).long()
        a, b = self.alpha[k, None, None], self.sigma[k, None, None]
        mu = self.location(observed, mask)
        r2 = torch.where(mask.bool().any((1, 2), keepdim=True), self.residual_mse, 1.0)
        z = torch.where(mask.bool(), 0.0, noisy)
        # D = b^2 + a^2 r^2. At unit scale use the exact identity a^2 + b^2 = 1.
        d = torch.where(r2 == 1.0, 1.0, b.square() + a.square() * r2)
        linear = b * (a * (1 - r2) * z - mu) / d
        if not self.correction:
            return linear
        features = (z - a * mu) * d.rsqrt()
        return linear + (r2 / d).sqrt() * self.core(features, observed, mask, t)


def times(size, device):
    base = 50 * torch.arange(STRATA, device=device)[:, None]
    return (base + torch.randint(1, 51, (STRATA, size), device=device)).flatten()


def construct(name, shape, config):
    model = base_construct(name, shape, config)
    if config["use_context"]:
        with torch.random.fork_rng(devices=[0]):
            core = ContextVelocityNet(
                *shape,
                config["width"],
                config["layers"],
                config["heads"],
                config["patch_size"],
            )
            core.load_state_dict(model.network.state_dict(), strict=True)
            torch.manual_seed(19017)
            model.network = ConditionalVelocity(core, model, shape)
    return model


def coordinates(model, x, m):
    if not model.config["anchored"]:
        return x
    anchor, scale = model.coordinates(x * m, m)
    # Keep observed values in signal units for the location network.
    return torch.where(m.bool(), x, (x - anchor) / scale)


def loss_sum(model, signal, target, m, t, noise):
    a = model.alpha[t, None, None]
    b = model.sigma[t, None, None]
    noisy = a * target + b * noise
    velocity = a * noise - b * target
    prediction = model.network(
        noisy, signal, m, t.float() / model.config["diffusion_steps"]
    )
    return ((prediction.float() - velocity).square() * (1 - m)).sum()


def train_step(model, optimizer, x, mask, microbatch, averaged=None, decay=0.999):
    if not model.config["use_context"]:
        return reference_step(model, optimizer, x, mask, microbatch, averaged, decay)
    check(
        microbatch % STRATA == 0,
        "A microbatch must contain complete sets of four time strata.",
    )
    target = coordinates(model, x, mask)
    optimizer.zero_grad(set_to_none=True)
    t = times(len(x), x.device).view(STRATA, len(x))
    noise = torch.randn((STRATA, *x.shape), device=x.device, dtype=x.dtype)
    weight = STRATA * (1 - mask).sum().clamp_min(1)
    total = torch.zeros((), device=x.device)
    # Count hidden positions over the whole update, including a short final batch.
    size = microbatch // STRATA
    for start in range(0, len(x), size):
        s = slice(start, start + size)
        loss = (
            loss_sum(
                model,
                x[s].repeat(STRATA, 1, 1),
                target[s].repeat(STRATA, 1, 1),
                mask[s].repeat(STRATA, 1, 1),
                t[:, s].flatten(),
                noise[:, s].flatten(0, 1),
            )
            / weight
        )
        loss.backward()
        total += loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        model.network.update_scale(target, mask)
        if averaged is not None:
            for left, right in zip(
                averaged.parameters(), model.parameters(), strict=True
            ):
                left.lerp_(right, 1 - decay)
            averaged.network.residual_mse.copy_(model.network.residual_mse)
    return total


@torch.no_grad()
def check_coordinates(train, cfg, device):
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(17)
        x = torch.as_tensor(train[:5], device=device)
        m = online_masks(x, 0.0)
        m[0].zero_()
        m[1, 0].zero_()
        for anchored in (False, True):
            options = dict(
                cfg, width=128, use_context=True, anchored=anchored, sample_fp32=True
            )
            model = construct("diffusion", x.shape[1:], options).to(device).eval()
            if anchored:
                model.anchor_scale[:, 1:] = 0.2
            signal = coordinates(model, x, m)
            a, s = model.coordinates(x * m, m)
            torch.testing.assert_close(
                torch.where(m.bool(), x, a + s * signal), x, rtol=1e-5, atol=2e-6
            )
            torch.testing.assert_close(signal[0], x[0])
            torch.testing.assert_close(
                model.network.location(signal, m), model.network.location(x, m)
            )
            with torch.random.fork_rng(devices=[0]):
                expected = model.loss(x, m)
            t = torch.randint(1, len(model.alpha), (len(x),), device=device)
            eps = torch.randn_like(x)
            actual = loss_sum(model, x, signal, m, t, eps) / (1 - m).sum()
            torch.testing.assert_close(expected, actual, rtol=1e-5, atol=2e-6)
            with torch.no_grad():
                model.network.location.proj[-1].weight.normal_(std=0.001)
            hidden_unknown = torch.where(m.bool(), x, torch.full_like(x, float("nan")))
            tm = t.float() / cfg["diffusion_steps"]
            torch.testing.assert_close(
                model.network(eps, x, m, tm), model.network(eps, hidden_unknown, m, tm)
            )
            model.network.update_scale(signal, m)
            check(
                bool(torch.isfinite(model.network.residual_mse).all()),
                "Invalid lead scale.",
            )
            _ = generate(model, train[:2], m[:2].cpu().numpy(), 1, 2, device, 9121)
            model.config["sample_fp32"] = False
            _ = generate(model, train[:2], m[:2].cpu().numpy(), 1, 2, device, 9121)
            del model
    print(
        "Checked original and residual coordinates, hidden-value isolation, loss parity and both sampler precisions on training windows.",
        flush=True,
    )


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
        if step % (25 if old_budget else 125) == 0 or step == 1:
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


def ladder(arrays, config, folder, device, limbs, hardware, part):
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
    for name, rung in PARTS[part].items():
        directory = folder / name
        options = dict(
            config,
            use_context=name != "R0_raw",
            width=192 if name == "R0_raw" else hardware["width"],
            microbatch=64 if name == "R0_raw" else hardware["microbatch"],
            times_per_record=1 if name == "R0_raw" else STRATA,
            precision="BF16 autocast" if name == "R0_raw" else "FP32",
            velocity_parameterization="original"
            if name == "R0_raw"
            else "preconditioned",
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
    return selections


def manifest_for_validation(folder):
    v = read(folder / "validation.json")
    return {
        "indices": v["indices"],
        "groups": v["groups"],
        "cases": {
            c: {
                "seed": v["cases"][c]["seed"],
                "mask_sha256": v["cases"][c]["mask_sha256"],
                "missing_fraction": v["cases"][c]["missing_fraction"],
            }
            for c in CASES
        },
    }


def finish_part(folder, part, design, selections):
    methods = [*CLASSICAL, *selections]
    files = ["manifest.json", "validation.json", "wiring.json", "throughput.json"]
    files.extend(f"{method}/{case}.json" for method in methods for case in CASES)
    files.extend(f"{method}/history.json" for method in selections if method != "R3")
    if "R4" in selections:
        files.append("R4/anchor.json")
    report = {
        "part": part,
        "design": design,
        "checkpoints": selections,
        "files": {f: file_hash(folder / f) for f in files},
    }
    write_json(folder / "completed.json", report)
    write_json(
        folder / "status.json",
        {"status": "complete", "sha256": file_hash(folder / "completed.json")},
    )
    print(f"Completed {part}. Scores and checkpoints: {folder}", flush=True)


def combine(design, part, config, hardware):
    folders = {p: ROOT / "ptbxl" / p / identity(design) for p in PARTS}
    for k, path in folders.items():
        if (
            not (path / "status.json").is_file()
            or read(path / "status.json")["status"] != "complete"
        ):
            print(
                f"Waiting for saved results from {k}. This session can stop. The second part will check both folders and export G1."
            )
            print(
                "If both parts have finished but Drive is still synchronizing, rerun either notebook once both folders are visible."
            )
            return
    out = folders[part] / "report"
    out.mkdir(parents=True, exist_ok=True)
    selections = {}
    scores = {}
    validation = None
    for k, path in folders.items():
        status = read(path / "status.json")
        check(
            status["sha256"] == file_hash(path / "completed.json"),
            f"Changed completion record for {k}.",
        )
        saved = read(path / "completed.json")
        check(
            saved["part"] == k
            and saved["design"] == design
            and read(path / "manifest.json") == design
            and set(saved["checkpoints"]) == set(PARTS[k]),
            f"Unexpected {k} lineage.",
        )
        for sub, digest in saved["files"].items():
            check(
                file_hash(path / sub) == digest,
                f"Changed or incomplete validation file: {path / sub}",
            )
        current = manifest_for_validation(path)
        if validation is None:
            validation = current
        check(
            current == validation,
            "The two notebooks used different validation records, groups or masks.",
        )
        for method, item in saved["checkpoints"].items():
            source = path / item["checkpoint"]
            check(
                source.is_file() and file_hash(source) == item["sha256"],
                f"Missing or changed checkpoint: {source}",
            )
            selections[method] = {
                **item,
                "checkpoint": str(source.relative_to(ROOT / "ptbxl")),
            }
        for method in (*CLASSICAL, *saved["checkpoints"]):
            record = {}
            for c in CASES:
                src = path / method / f"{c}.json"
                data = read(src)
                digest = None if method in CLASSICAL else selections[method]["sha256"]
                check(
                    data["checkpoint_sha256"] == digest
                    and data["case"] == c
                    and data["method"] == method
                    and data["records"] == config["validation_records"]
                    and data["draws"]
                    == (1 if method in CLASSICAL else config["gate_draws"]),
                    f"Unexpected scores: {src}",
                )
                record[c] = [v["fair_crps"] for v in data["per_record"]]
                if method not in scores:
                    write_json(out / method / src.name, data)
            if method in scores:
                for c in CASES:
                    np.testing.assert_allclose(
                        record[c], scores[method][c], rtol=1e-7, atol=1e-10
                    )
            else:
                scores[method] = record
        for sub in saved["files"]:
            if sub in ("wiring.json", "throughput.json") or sub.endswith(
                ("/history.json", "/anchor.json")
            ):
                write_json(out / sub, read(path / sub))
    check(
        selections["R2"]["sha256"] == selections["R3"]["sha256"],
        "R3 must reuse the selected R2 weights.",
    )
    groups = np.asarray(validation["groups"])
    check(
        len(groups) == config["validation_records"] == 256,
        "Expected 256 validation records.",
    )
    result = gate_table(scores, groups, config)
    pair = {
        c: contrast(
            scores["R0"][c],
            scores["R0_raw"][c],
            groups,
            config["bootstrap_repeats"],
            config["validation_seed"],
        )
        for c in CASES
    }
    result.update(
        checkpoints=selections,
        hardware=hardware,
        study=design,
        precision_contrast_available=True,
        validation_sha256=identity(validation),
        mask_hashes={c: validation["cases"][c]["mask_sha256"] for c in CASES},
        repair_contrast={"left": "R0", "right": "R0_raw", "paired": pair},
        protocol_notes=[
            "R0_raw is the original width-192 epoch reference with repository training precision. It is a separate before-repair comparison.",
            "R0 keeps the epoch recipe and uses width 128, observed-only interpolation, the location branch, FP32 training and four noise draws per record. The comparison with R0_raw cannot attribute a change to one component.",
            "R0 through R4 retain the repaired width-128 model from 10. R1, R2 and R4 use 12,000 updates. R3 reuses R2. R4 fits channel and distance scales on training data only.",
            "Changes are cumulative. Keep decisions use the incumbent. Adjacent contrasts are also reported.",
            "The 32 checkpoint-selection records belong to the 256 validation records. One seed. Validation screening only.",
        ],
    )
    print(
        "R0 minus R0_raw includes changes in width, parameterization, training precision and noise budget."
    )
    for case, row in pair.items():
        print(
            f"{case}-50: {row['difference']:+.7f} (paired SE {row['paired_record_se']:.7f})."
        )
    write_json(out / "g1.json", result)
    print_table(result)
    export_gate(out, result)
    bundle = out / "g1_ptbxl.zip"
    with ZipFile(bundle) as z:
        check(
            z.testzip() is None
            and z.read("g1.json") == (out / "g1.json").read_bytes()
            and all(f"{m}/{c}.json" in z.namelist() for m in scores for c in CASES),
            "Incomplete G1 export.",
        )
    write_json(
        out / "status.json",
        {
            "status": "complete",
            "bundle_sha256": file_hash(bundle),
            "verdict": result["verdict"],
            "selected": result["selected"],
        },
    )
    print(f"Verified validation bundle: {bundle}")
    print(
        "Stopped at G1. No test evaluation, final training or MNAR study was started."
    )


def main(name, part):
    require_colab()
    check(
        name == "ptbxl"
        and part in PARTS
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported(),
        "Use the same G4 profile as 08 and 10.",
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
        and cfg["checkpoint_records"] == 32
        and cfg["diffusion_steps"] == 200,
        "Unexpected WP1 code or settings.",
    )
    harness = read(DRIVE / "studies" / cfg["study_id"] / STUDY / "harness/harness.json")
    check(
        harness["passed"]
        and harness["config"] == cfg
        and harness["cohorts"][name]["sha256"] == cfg["cohorts"][name]["sha256"],
        "The CPU check does not match this release.",
    )
    source, report, hw = passed_width(cfg, device)
    design = {
        "dataset": name,
        "source": file_hash(Path(__file__)),
        "release": STUDY,
        "parent_id": source.name,
        "parent_scores": file_hash(source / "comparison.json"),
        "parent_checkpoint": report["checkpoint_sha256"],
        "timing_id": EIGHT_ID,
        "timing_scores": file_hash(EIGHT / "throughput.json"),
        "gpu": hw["gpu"],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "seed": cfg["seed"],
        "selection": ["R0", "R1", "R2", "R3", "R4"],
        "reference": "R0_raw",
        "context": "interpolation",
        "location_width": HIDDEN,
        "times_per_record": STRATA,
        "scope": "PTB-XL validation only. Stop at G1.",
    }
    config = dict(cfg, dataset=name)
    folder = ROOT / name / part / identity(design)
    folder.mkdir(parents=True, exist_ok=True)
    print(f"WP1.3 | PTB-XL | {part} | {hw['gpu']}\nStudy: {folder}", flush=True)
    print(
        "Verified 07, 08 and the width-128 G0 result from 10. All models start from fresh weights.",
        flush=True,
    )
    spec = folder / "manifest.json"
    status = folder / "status.json"
    if not spec.exists():
        write_json(spec, design)
    check(read(spec) == design, "The run manifest changed.")
    if status.is_file() and read(status)["status"] == "complete":
        print(f"Reusing {part}. No training required.")
        combine(design, part, config, hw)
        return
    write_json(status, {"status": "running"})
    try:
        arrays = input_arrays(DRIVE, name, cfg)
        for split in ("train", "validation"):
            check(
                len(arrays[split]) == harness["cohorts"][name][split],
                f"Changed {split} count.",
            )
        print(
            f"Training records: {len(arrays['train']):,}. Validation: 256 records, 19 draws, three 50% cases. Generation batch {hw['generation_batch']}."
        )
        print(
            "The measured final-training budget is separate from the validation ladder."
        )
        print(
            "R0_raw and R0 use 150 epochs each."
            if part == "12A"
            else "R1, R2 and R4 use 12,000 updates each. R3 reuses the R2 checkpoint.",
            flush=True,
        )
        write_json(folder / "throughput.json", hw)
        write_json(
            folder / "wiring.json",
            {k: v for k, v in report["width_128"].items() if k != "train_indices"},
        )
        check_coordinates(arrays["train"], config, device)
        mark = harness["cohorts"][name].get("limbs", {}).get("mark_determined", False)
        selections = ladder(arrays, config, folder, device, mark, hw, part)
        finish_part(folder, part, design, selections)
    except BaseException as exc:
        write_json(status, {"status": "stopped", "reason": str(exc)})
        raise
    combine(design, part, config, hw)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
