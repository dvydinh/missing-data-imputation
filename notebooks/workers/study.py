"""Colab study after G1. The model and score implementations are frozen with the two WP1 workers."""

import copy
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone
from functools import lru_cache
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import torch
from scipy import stats
from scipy.special import softmax
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
import gas_wp1 as gas
import ptb_wp1 as ecg
from diffusion_imputation.common import write_json as _save, file_hash, require_colab
from diffusion_imputation.models.oracle import ControlledOracle
from diffusion_imputation.data.cohorts import controlled_records
from diffusion_imputation.data.masks import online_masks, benchmark_masks
from diffusion_imputation.evaluation.gates import CASES, CLASSICAL, gate_table, contrast
from diffusion_imputation.evaluation.metrics import benchmark_score, position_strata
from diffusion_imputation.experiments.generator_data import protocol, input_arrays
from diffusion_imputation.experiments.generator_study import identity, validation_crps
from diffusion_imputation.training.components import training_masks, atomic_checkpoint, construct
from diffusion_imputation.training.updates import templates, learning_rate
from diffusion_imputation.models.baselines import (
    classical_samples,
    complete_knn,
    channel_covariance,
    ccr_samples,
)
from diffusion_imputation.identification.program import MechanismProgram

DRIVE = ecg.DRIVE
VERSION = os.environ["STUDY_RELEASE"]
ROOT = DRIVE / "studies" / "post-g1-ab-v1" / VERSION
MEASURED = ("ptbxl", "gas")
CONTROL = ("gaussian", "mixture", "student_t")
SEEDS = (17, 29, 43, 53, 67)
CORE = ("entry50", "block10", "block50", "block90", "blackout50")
FID = ("entry50", "block50", "blackout50", "entry90")
SAMPLERS = (
    "direct",
    "replacement",
    "repaint",
    "guidance",
    "prior_replacement",
    "prior_repaint",
    "prior_guidance",
)
PROFILE = {"ptbxl": (128, 11245, 2), "gas": (192, 40000, 4)}
PINS = {
    "ptbxl": "dde2541042029f4228c4daa972b39f12f524b0ec58a886e951d6b6249152e993",
    "gas": "5e0e6578ec3e24934b565c5101b3ff6e850d350f78d7c54869cebea7b27ea5b0",
}
DEVICE = torch.device("cuda:0")
CONTROL_ROOT = DRIVE / "studies" / "wp2-controls-v1" / os.environ["CONTROL_RELEASE"]
CFG = protocol()
GAMMA = [1, 1.25, 1.5, 2, 3, 4, 6]


def check(condition, message):
    if not condition:
        raise RuntimeError(str(message))


def read(path):
    check(path.is_file(), f"Missing {path}. Check the previous notebook and Drive synchronization.")
    return json.loads(path.read_text())


def stamp():
    return datetime.now(timezone.utc).isoformat()


def seedof(*keys):
    return int(identity(keys)[:8], 16)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def fixed(path, value):
    if path.is_file():
        check(read(path) == native(value), f"Conflicting result in {path}")
    else:
        save(path, value)


def npfile(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as h:
        np.savez_compressed(h, **kw)
    tmp.replace(path)


def cached(path, call):
    if path.is_file():
        return read(path)
    obj = call()
    save(path, obj)
    return obj


def case_mask(shape, c, tag):
    return benchmark_masks(shape, c[:-2], int(c[-2:]) / 100, seedof("mask", tag, c))


def grouped(g):
    return np.asarray([f"{x.rsplit('-', 1)[0]}-{int(x.rsplit('-', 1)[1]) // 4}" for x in g])


def review():
    check(identity(CFG) == ecg.STUDY, "The embedded WP1 release does not match the harness.")
    harness = read(DRIVE / "studies" / CFG["study_id"] / ecg.STUDY / "harness/harness.json")
    check(harness["passed"] and harness["config"] == CFG, "Unverified WP0 harness.")
    gates = {}
    for d in MEASURED:
        pt = d == "ptbxl"
        folders = [ecg.ROOT / d / p / PINS[d] for p in ecg.PARTS] if pt else [ecg.ROOT / d / PINS[d]]
        for f in folders:
            status = read(f / "status.json")
            check(status["status"] == "complete", f"Wait for {f.parent.name} to finish.")
            if pt:
                check(status["sha256"] == file_hash(f / "completed.json"), f"Invalid {f}")
        reports = (
            [f / "report" for f in folders if (f / "report/status.json").is_file()] if pt else folders
        )
        check(
            reports,
            "Both parts finished but the PTB-XL report is missing. Rerun either completed part after Drive sync.",
        )
        groupdata = ecg.manifest_for_validation(folders[0])
        check(
            all(ecg.manifest_for_validation(f) == groupdata for f in folders),
            "Different validation records or masks.",
        )
        f = reports[0]
        b = f / f"g1_{d}.zip"
        status = read(f / "status.json")
        check(
            status["status"] == "complete" and status["bundle_sha256"] == file_hash(b),
            "Invalid G1 archive.",
        )
        with ZipFile(b) as z:
            check(z.testzip() is None, "Corrupt G1 zip.")
            g = json.loads(z.read("g1.json"))
            check(
                g == read(f / "g1.json") and all(read(other / "g1.json") == g for other in reports),
                "Ambiguous G1 reports.",
            )
            s = g["study"]
            check(
                identity(s) == PINS[d]
                and s["source"] == file_hash(Path((ecg if pt else gas).__file__))
                and s["release"] == ecg.STUDY,
                "WP1 lineage mismatch",
            )
            check(
                g["validation_sha256"]
                == (identity(groupdata) if pt else file_hash(f / "validation.json")),
                "Validation manifest mismatch",
            )
            scores = {}
            for m in [*CLASSICAL, "R0_raw", "R0", "R1", "R2", "R3", "R4"]:
                scores[m] = {}
                for c in CASES:
                    a = json.loads(z.read(f"{m}/{c}.json"))
                    check(
                        a["checkpoint_sha256"]
                        == (None if m in CLASSICAL else g["checkpoints"][m]["sha256"]),
                        "Mismatched score checkpoint.",
                    )
                    check(
                        a["method"] == m
                        and a["case"] == c
                        and a["records"] == 256
                        and a["draws"] == (1 if m in CLASSICAL else 19),
                        "Invalid G1 cell",
                    )
                    scores[m][c] = [r["fair_crps"] for r in a["per_record"]]
            for model, chk in g["checkpoints"].items():
                path = (ecg.ROOT / d if pt else f) / chk["checkpoint"]
                check(
                    path.is_file() and file_hash(path) == chk["sha256"],
                    f"Missing or changed {model} weights at {path}.",
                )
            for c in CASES:
                mask = benchmark_masks(
                    (256, *CFG["cohorts"][d]["shape"]), c, 0.5, CFG["mask_seed"] + CASES.index(c)
                )
                check(
                    digest(mask.astype(bool)) == groupdata["cases"][c]["mask_sha256"],
                    "The stored validation masks differ from the design.",
                )
            check(
                g["checkpoints"]["R2"]["sha256"] == g["checkpoints"]["R3"]["sha256"],
                "R2/R3 checkpoint mismatch",
            )
            calc = gate_table(scores, np.asarray(groupdata["groups"]), dict(CFG, dataset=d))
            check(
                all(g[k] == v for k, v in calc.items()),
                "Could not reproduce the selected configuration or G1 verdict.",
            )
            hw = g["hardware"]
            check(
                (hw["width"], hw["final_updates"], hw["generation_batch"]) == PROFILE[d],
                "Unexpected throughput profile.",
            )
            gates[d] = dict(
                **calc,
                hardware=hw,
                g1_hash=file_hash(f / "g1.json"),
                archive=str(b),
                validation=identity(groupdata),
                mark=harness["cohorts"][d].get("limbs", {}).get("mark_determined", False),
            )
            print(f"{d} | {g['selected']} | G1 {g['verdict']} | {hw['final_updates']:,} planned updates")
            for rung, r in g["fair_crps"].items():
                print(f"{rung:15s}", " ".join(f"{c} {r[c]:.7g}" for c in CASES))
            for c, v in g["gate_cases"].items():
                print(c, v["best_classical"], round(v["difference"], 7), v["group_bootstrap95"])
            if g["selected"] == "R0":
                print(
                    "R0 retains its original epoch budget. The update cap applies only to R1 and later."
                )
    fixed(ROOT / "review.json", dict(release=VERSION, gates=gates))
    print("Review the two G1 decisions before training. No new training or test access.")
    print(ROOT / "review.json")


@lru_cache(None)
def gates():
    r = read(ROOT / "review.json")
    check(r["release"] == VERSION, "Wrong review release")
    return r["gates"]


def members(d):
    return SEEDS if d in MEASURED else ((17,) if d == "legacy" else SEEDS[:3])


def kind(d):
    return "gaussian" if d == "legacy" else d


def population(d, n, split):
    return controlled_records(
        np.random.default_rng(seedof(d, split)), (n, 4, 64), kind(d), 0 if d == "legacy" else 0.9
    )


def oracle(d, s):
    return ControlledOracle(
        kind(d), np.zeros((1, 4, 1)), np.ones((1, 4, 1)), (4, 64), s, 0 if d == "legacy" else 0.9
    )


@lru_cache(1)
def data(d):
    if d in MEASURED:
        a = input_arrays(DRIVE, d, CFG)
        check(len(a["validation"]) >= 2000, "Insufficient validation data for the coherence test")
        return a
    return dict(
        train=population(d, 32768, "train"),
        validation=population(d, 2048, "validation"),
        scale=np.ones((1, 4, 1)),
        mean=np.zeros((1, 4, 1)),
    )


def archive(d):
    return (
        DRIVE
        / "studies/stage1-confirmatory-v1/jobs"
        / f"{d}-s17-entry-r10/prepare"
        / CFG["cohorts"][d]["prepare"]
    )


def valset(d, n):
    a = data(d)
    ix = np.random.default_rng(CFG["validation_seed"]).choice(len(a["validation"]), 256, replace=False)
    x = a["validation"][ix]
    masks = {
        case + "50": benchmark_masks(x.shape, case, 0.5, CFG["mask_seed"] + j)[:n]
        for j, case in enumerate(CASES)
    }
    return x[:n], masks


def modeldir(d, s, m):
    return (ROOT if d in MEASURED else CONTROL_ROOT) / "training" / d / str(s) / m


def cfg(d, s, m):
    width, updates, batch = PROFILE.get(d, (96, 20000, 16))
    r = int(gates()[d]["selected"][1]) if d in MEASURED else 3
    prior = m == "prior"
    old = r == 0
    return dict(
        CFG,
        dataset=d,
        seed=s,
        width=width,
        updates=updates,
        baseline_width=512,
        generation_batch=batch,
        layers=6 if d in MEASURED else 4,
        patch_size=10 if d in MEASURED else 4,
        epoch_budget=old,
        mask_source="library" if r <= 1 else "online",
        sample_fp32=r >= 3 or prior,
        anchored=r == 4 and m == "diffusion",
        use_context=d in MEASURED,
        unconditional_probability=1.0 if prior else 0.15,
        microbatch=256 if d == "ptbxl" else 64,
        final_study=VERSION if d in MEASURED else CONTROL_ROOT.name,
        review=identity(gates()) if d in MEASURED else None,
        rung=r,
    )


def get_model(d, name, shape, conf):
    if name in ("diffusion", "prior"):
        return (ecg if d == "ptbxl" else gas).construct("diffusion", shape, conf)
    if name == "regressor" and d in MEASURED:
        # At terminal time z=0, -v is the direct x0 estimate. Both ECG branches are active.
        model = (ecg if d == "ptbxl" else gas).construct("diffusion", shape, conf)
        return Direct(model.network)
    return construct(name, shape, conf)


class Direct(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, x, m):
        t = torch.ones(len(x), device=x.device)
        return -self.network(torch.zeros_like(x), x * m, m, t)

    def loss(self, x, m):
        return ((self(x, m) - x).square() * (1 - m)).sum() / (1 - m).sum().clamp_min(1)

    def sample(self, x, m, k):
        return torch.where(m.bool(), x, self(x, m))[:, None]


def load_model(d, s, name):
    folder = modeldir(d, s, name)
    meta = read(folder / "done.json")
    check(
        meta["config"] == cfg(d, s, name) and meta["sha256"] == file_hash(folder / "best.pt"),
        f"Changed checkpoint {folder}",
    )
    obj = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = (
        csdi_model(d)
        if name == "csdi"
        else get_model(d, name, data(d)["train"].shape[1:], meta["config"])
    )
    model.load_state_dict(obj["weights"], strict=True)
    return model.to(DEVICE).eval().requires_grad_(False)


def to_native(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj).__name__)


def native(obj):
    return json.loads(json.dumps(obj, default=to_native, allow_nan=False))


def save(path, obj):
    _save(path, native(obj))


def csdi_model(d):
    from diffusion_imputation.legacy.query_comparator import upstream, REVISION
    import yaml

    model = upstream(data(d)["train"].shape[1], DEVICE)
    model.defaults = yaml.safe_load(
        (Path("/content") / ("csdi-" + REVISION) / "config/base.yaml").read_text()
    )["train"]
    return model


def conditional_path(net, y, m, k, method, w):
    variant = method.removeprefix("prior_")
    x = y.repeat_interleave(k, 0)
    mask = m.repeat_interleave(k, 0)
    empty = torch.zeros_like(x)
    z = torch.randn_like(x)
    grid = (
        torch.linspace(len(net.alpha) - 1, 0, net.config["sampling_steps"] + 1).round().long().tolist()
    )
    for t, s in zip(grid, grid[1:]):
        a, b = net.alpha[t], net.sigma[t]
        sa, sb = net.alpha[s], net.sigma[s]
        time_id = torch.full((len(x),), t / grid[0], device=z.device)
        ratio = a / sa
        c = ratio * sb.square() / b.square()
        for j in range(5 if variant == "repaint" else 1):
            if variant == "guidance":
                with torch.enable_grad():
                    z = z.detach().requires_grad_(True)
                    x0 = a * z - b * net.network(z, empty, empty, time_id)
                    grad = torch.autograd.grad(((x0 - x) * mask).square().sum(), z)[0]
                    clean = x0.detach() - 0.5 * w * a * grad * (1 - mask)
                z = z.detach()
            else:
                clean = a * z - b * net.network(z, empty, empty, time_id)
            z = (sa - c * a) * clean + c * z
            if s:
                z = z + sb * (1 - ratio * c).clamp_min(0).sqrt() * torch.randn_like(z)
            z = torch.where(mask.bool(), sa * x + sb * torch.randn_like(x) if s else x, z)
            if variant == "repaint" and j < 4:
                z = ratio * z + (1 - ratio.square()).clamp_min(0).sqrt() * torch.randn_like(z)
    return z.reshape(len(y), k, *y.shape[1:])


@torch.no_grad()
def predict(net, x, mask, k, seed, mode="direct", w=1, verbose=False):
    check(mode in (*SAMPLERS, "csdi", "empty"), "Unknown sampling mode")
    net.eval()
    channels = x.shape[1]
    capacity = {12: (78 if k == 39 else 38), 16: (156 if k == 39 else 76), 4: 768}[channels]
    if mode.endswith("guidance"):
        capacity = min(capacity, 32 if channels != 4 else 256)
    if mode == "csdi":
        capacity = {12: 8, 16: 16, 4: 128}[channels]
    step = max(1, capacity // k)
    out = []
    tick = time.monotonic()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        for start in range(0, len(x), step):
            m = torch.as_tensor(mask[start : start + step], device=DEVICE)
            y = torch.as_tensor(x[start : start + step], device=DEVICE) * m
            chunks = []
            for off in range(0, k, capacity):
                count = min(capacity, k - off)
                if mode == "csdi":
                    from diffusion_imputation.legacy.query_comparator import side_info

                    # Flatten independent draws into the batch to avoid K sequential reverse chains.
                    ys = y.repeat_interleave(count, 0)
                    ms = m.repeat_interleave(count, 0)
                    z = net.impute(ys, ms, side_info(net, ms), 1).reshape(len(m), count, *m.shape[1:])
                    z = torch.where(m[:, None].bool(), y[:, None], z)
                elif mode in ("direct", "empty"):
                    mixed = not getattr(net, "config", {}).get("sample_fp32", True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
                        z = net.sample(y, m, count)
                else:
                    z = conditional_path(net, y, m, count, mode, w)
                chunks.append(z.float())
            z = torch.cat(chunks, 1)
            check(
                z.shape == (len(y), k, *m.shape[1:])
                and torch.isfinite(z).all()
                and torch.equal(z * m[:, None], y[:, None].expand_as(z)),
                "Invalid draws or changed observations",
            )
            out.append(z.cpu().numpy())
            if verbose and time.monotonic() - tick > 45:
                print(f"{mode} | sampled {start + len(y)}/{len(x)} records | K={k}")
                tick = time.monotonic()
    return np.concatenate(out)


def prior_draws(net, d, n, seed):
    x = np.zeros((n, *data(d)["train"].shape[1:]), np.float32)
    return predict(net, x, x, 1, seed, "empty", verbose=True)[:, 0]


def eval_cache(model, x, m, k, seed, mode, w, folder, chunk=32):
    pieces = []
    for i in range(0, len(x), chunk):
        p = folder / f"{i}.npz"
        if not p.exists():
            samples = predict(
                model, x[i : i + chunk], m[i : i + chunk], k, seedof(seed, i), mode, w, True
            )
            npfile(p, draws=samples)
        with np.load(p) as a:
            pieces.append(a["draws"])
        print(f"{folder.name} | {mode} | {min(i + chunk, len(x))}/{len(x)} | K={k}")
    return np.concatenate(pieces)


def clear_cache(folder):
    for p in folder.glob("*.npz"):
        if p.stem.isdigit():
            p.unlink()


def fit(d, s, name):
    folder = modeldir(d, s, name)
    folder.mkdir(parents=True, exist_ok=True)
    conf = cfg(d, s, name)
    done = folder / "done.json"
    if done.exists():
        meta = read(done)
        check(
            meta["config"] == conf and meta["sha256"] == file_hash(folder / "best.pt"),
            f"Changed model: {folder}",
        )
        print("Verified completed model", folder)
        return
    a = data(d)
    train = a["train"]
    xval, masks = valset(d, 32)
    baseline_crps = {
        c: validation_crps(xval, m, classical_samples("interpolation", train, xval * m, m))
        for c, m in masks.items()
    }
    torch.manual_seed(s)
    is_csdi = name == "csdi"
    old = conf["epoch_budget"]
    model = csdi_model(d) if is_csdi else get_model(d, name, train.shape[1:], conf).to(DEVICE)
    library = templates(train.shape[1:], conf, DEVICE) if conf["mask_source"] == "library" else None

    def draw(x):
        p = conf["unconditional_probability"]
        return online_masks(x, p) if library is None else training_masks(x, library, p)

    statefile = folder / "last.pt"
    state = torch.load(statefile, map_location="cpu", weights_only=True) if statefile.exists() else None
    if conf["anchored"] and not state:
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(s + 1001)
            scale, counts = gas.fit_anchor_scale(train, DEVICE, 64, draw)
            model.anchor_scale.copy_(scale)
            save(folder / "anchor.json", dict(rms=scale.tolist(), counts=counts.tolist()))
    batch = 512 if old else 64
    per_epoch = math.ceil(len(train) / batch)
    limit = 150 * per_epoch if old else conf["updates"]
    cap = None
    if is_csdi:
        from diffusion_imputation.legacy.query_comparator import csdi_loss

        baseline = read(modeldir(d, s, "diffusion") / "done.json")
        check(baseline["config"] == cfg(d, s, "diffusion"), "Different CSDI parent")
        cap = 1.5 * baseline["train_seconds"]
        opt = torch.optim.Adam(model.parameters(), lr=float(model.defaults["lr"]), weight_decay=1e-6)
        interval = max(1, limit // 50)
        print(f"CSDI | sequence budget {baseline['sequences']:,} | training cap {cap / 60:.1f} min")
    else:
        opt = torch.optim.AdamW(
            model.parameters(), lr=conf["learning_rate"], weight_decay=conf["weight_decay"]
        )
        interval = 10 * per_epoch if old else 2000
    avg = None if old or is_csdi else copy.deepcopy(model).requires_grad_(False).eval()
    step = 0
    elapsed = 0.0
    history = []
    samples = 0
    updates = 0
    best = None
    reason = ""
    if state:
        check(state["config"] == conf and state["name"] == name, "Invalid resume state.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if avg is not None:
            avg.load_state_dict(state["ema"])
        step, elapsed, history, samples, updates, best, reason = (
            state[k] for k in ("step", "elapsed", "history", "samples", "updates", "best", "reason")
        )
        del state
    print(f"{d} seed {s} | {name} | start {step}/{limit} | batch {batch}")

    def persist():
        atomic_checkpoint(
            statefile,
            dict(
                config=conf,
                name=name,
                model=model.state_dict(),
                opt=opt.state_dict(),
                ema=None if avg is None else avg.state_dict(),
                step=step,
                elapsed=elapsed,
                history=history,
                samples=samples,
                updates=updates,
                best=best,
                reason=reason,
            ),
        )
        save(folder / "history.json", history)

    order = None
    torch.cuda.synchronize()
    start = time.monotonic()
    last_print = start
    while step < limit and not reason:
        step += 1
        if old:
            epoch, pos = divmod(step - 1, per_epoch)
            if pos == 0 or order is None:
                order = np.random.default_rng(s + epoch).permutation(len(train))
            ids = order[pos * batch : (pos + 1) * batch]
        else:
            ids = torch.randint(
                len(train), (batch,), generator=torch.Generator().manual_seed(s + step)
            ).numpy()
            if not is_csdi:
                opt.param_groups[0]["lr"] = learning_rate(step, conf)
        x = torch.as_tensor(train[ids], device=DEVICE)
        torch.manual_seed(s + 10000000 + step)
        mask = draw(x)
        torch.manual_seed(s + 20000000 + step)
        model.train()
        if is_csdi:
            micro = int(model.defaults["batch_size"])
            for t, u in zip(x.split(micro), mask.split(micro)):
                opt.zero_grad(set_to_none=True)
                loss = csdi_loss(model, t, u)
                check(torch.isfinite(loss), "CSDI loss diverged.")
                loss.backward()
                opt.step()
                updates += 1
                samples += len(t)
                torch.cuda.synchronize()
                if elapsed + time.monotonic() - start >= cap:
                    reason = "wall_clock_cap"
                    break
        else:
            runner = ecg if name in ("diffusion", "prior") and d == "ptbxl" else gas
            loss = runner.train_step(model, opt, x, mask, conf["microbatch"], avg, conf["ema_decay"])
            updates += 1
            samples += len(x)
        now = time.monotonic()
        if step % 250 == 0 or step == 1 or now - last_print > 45:
            print(
                f"{d} s{s} {name} | {step}/{limit} | loss {loss.item():.6g} | train {(elapsed + now - start) / 60:.1f} min | peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB"
            )
            last_print = now
        valid = step % interval == 0 or step == limit or reason
        if not valid and step % 500:
            continue
        torch.cuda.synchronize()
        elapsed += time.monotonic() - start
        if valid:
            est = (avg if avg is not None else model).eval()
            values = {}
            with torch.no_grad(), torch.random.fork_rng(devices=[0]):
                torch.manual_seed(2517)
                if is_csdi or name == "prior":
                    vx = torch.as_tensor(xval, device=DEVICE)
                    for c, m in masks.items():
                        vm = torch.as_tensor(m, device=DEVICE)
                        if is_csdi:
                            values[c] = float(
                                torch.stack(
                                    [csdi_loss(est, t, u) for t, u in zip(vx.split(8), vm.split(8))]
                                ).mean()
                            )
                        else:
                            # Dedicated unconditional models never see a nonempty mask during fitting.
                            values[c] = float(est.loss(vx, torch.zeros_like(vm)))
                else:
                    for c, m in masks.items():
                        pred = predict(
                            est,
                            xval,
                            m,
                            19 if name in ("diffusion", "vae") else 1,
                            seedof("monitor", d, c),
                        )
                        values[c] = validation_crps(xval, m, pred)
            score = float(np.mean(list(values.values())))
            check(math.isfinite(score), "Non-finite validation loss")
            tag = "denoising loss" if is_csdi or name == "prior" else "fair CRPS"
            print(
                f"{name} {step} | validation {tag} {score:.7f} | "
                + ", ".join(f"{k} {v:.6g}" for k, v in values.items())
            )
            if tag == "fair CRPS":
                ref = baseline_crps["block50"]
                print(
                    f"Block 50% | interpolation {ref:.7g} | model minus interpolation {values['block50'] - ref:+.7g}"
                )
            if best is None or score < best["score"]:
                best = dict(
                    weights={k: v.detach().cpu().clone() for k, v in est.state_dict().items()},
                    step=step,
                    score=score,
                )
            history.append(
                dict(
                    step=step, seconds=elapsed, values=values, score=score, metric=tag, sequences=samples
                )
            )
            if is_csdi and not reason:
                past = [r["score"] for r in history if r["step"] <= step - math.ceil(limit / 10)]
                if past and best["score"] > 0.99 * min(past):
                    reason = "plateau"
        persist()
        torch.cuda.synchronize()
        start = time.monotonic()
    atomic_checkpoint(folder / "best.pt", best)
    save(
        done,
        dict(
            config=conf,
            sha256=file_hash(folder / "best.pt"),
            train_seconds=elapsed,
            updates=updates,
            sequences=samples,
            selected=best["step"],
            stop=reason or "budget",
            cap_seconds=cap,
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(),
            parameters=sum(v.numel() for v in model.parameters()),
        ),
    )
    print(f"{d} {name} s{s} | selected {best['step']} | {reason or 'budget reached'}")


def train_job(d, s):
    names = ["diffusion", "regressor", "ae", "vae", "prior"]
    if d == "legacy":
        names = ["diffusion"]
    for name in names:
        fit(d, s, name)
        torch.cuda.empty_cache()


STARTERS = {
    "13A": [("gaussian", 17), ("mixture", 29)],
    "13B": [("gaussian", 29), ("student_t", 43)],
    "13C": [("gaussian", 43), ("mixture", 43), ("student_t", 29)],
    "13D": [("legacy", 17), ("mixture", 17), ("student_t", 17)],
}


def ready(gpu):
    require_colab()
    check(identity(CFG) == ecg.STUDY, "WP1 release mismatch.")
    check(DRIVE.exists(), "Open the same Google Drive used for WP1.")
    if gpu:
        check(torch.cuda.is_available(), "Select a G4 GPU runtime.")
        card = torch.cuda.get_device_properties(0)
        check(
            "6000" in card.name and card.total_memory >= 63.81e9,
            "Use the RTX PRO 6000 G4 profile for comparability.",
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print(f"{card.name} | {card.total_memory / 1e9:.2f} GB | Torch {torch.__version__}")


def start_lane(action):
    ready(True)
    consent()
    print("Simulated controls only. G1 review verified.")
    for d, s in STARTERS[action]:
        print(f"{d} | seed {s} | 32,768 training records | {CONTROL_ROOT}")
        train_job(d, s)
    fixed(CONTROL_ROOT / f"{action}.json", dict(release=CONTROL_ROOT.name, jobs=STARTERS[action]))
    print(f"{action} complete | {CONTROL_ROOT / (action + '.json')}")


def source_for(mode):
    return "prior" if mode.startswith("prior_") else "diffusion"


def directions(rng, n):
    a = rng.normal(size=(n, 128))
    return a / np.linalg.norm(a, axis=0)


def sliced(a, b, v):
    return np.mean((np.sort(a @ v, axis=0) - np.sort(b @ v, axis=0)) ** 2)


def energy(a, b):
    return 2 * cdist(a, b).mean() - cdist(a, a).mean() - cdist(b, b).mean()


def gaussian_metrics(x, mu, cov, hidden, v):
    k = len(x)
    diff = x - mu
    offset = diff.mean(axis=0)
    est = np.atleast_2d(np.cov(diff, rowvar=False))

    def corr(c):
        sd = np.sqrt(np.maximum(np.diag(c), 1.0e-24))
        return c / np.outer(sd, sd)

    err = np.abs(corr(est) - corr(cov))
    channel, instant = divmod(hidden, 64)
    lag = (abs(np.subtract.outer(instant, instant)) == 1) & np.equal.outer(channel, channel)
    sync = np.equal.outer(instant, instant) & np.not_equal.outer(channel, channel)
    sd = np.sqrt(((cov @ v) * v).sum(0))
    ordered = np.sort(diff @ v, axis=0)
    jumps = np.diff(stats.norm.pdf(stats.norm.ppf(np.arange(k + 1) / k)))
    w = (ordered**2).mean(0) + 2 * sd * (jumps @ ordered) + sd**2
    block = []
    for t in np.unique(instant):
        ix = np.where(instant == t)[0]
        sub = np.ix_(ix, ix)
        chol = np.linalg.cholesky(cov[sub])
        eig = np.linalg.eigvalsh(chol.T @ est[sub] @ chol)
        square = offset[ix] @ offset[ix] + np.trace(est[sub] + cov[sub]) - 2 * np.sqrt(eig.clip(0)).sum()
        block.append(max(0, square) / len(ix))
    return dict(
        mean=offset @ offset / np.trace(cov),
        variance=np.exp(np.log((est.diagonal() / cov.diagonal()).clip(1e-30)).mean()),
        lag=err[lag].mean() if lag.any() else None,
        same_time=err[sync].mean() if sync.any() else None,
        sliced_w2_sq=w.mean() / cov.diagonal().mean(),
        block_w2_sq=np.mean(block) / cov.diagonal().mean(),
    )


def fidelity(d, s, c, y, m, z):
    k = z.shape[1]
    rng = np.random.default_rng(seedof("fidelity", d, s, c))
    o = oracle(d, seedof("exact", d, s, c))
    ref = o.sample(y * m, m, k)
    ref2 = o.sample(y * m, m, k)
    rows = []
    floors = []
    ranks = np.zeros(k + 1)
    base = []
    for i, mask in enumerate(m):
        obs, h, coo, gain, L, _ = o.conditional_parts(mask)
        a, b, e = [x[i].reshape(k, -1)[:, h].astype(float) for x in (z, ref, ref2)]
        truth = y[i].ravel()
        v = directions(rng, len(h))
        if d == "gaussian":
            mu = gain @ truth[obs]
            cov = L @ L.T
            for records, draws in ((rows, a), (floors, b)):
                records.append(gaussian_metrics(draws, mu, cov, h, v))
            ranks += np.bincount((a < truth[h]).sum(0), minlength=k + 1)
            # Randomly relabel one of K+1 exact exchangeable records as truth, jointly across all coordinates.
            pool = np.vstack((b, truth[h]))
            order = np.argsort(np.argsort(pool, axis=0), axis=0)
            base.append(order.astype(np.uint16))
        else:
            for records, draws in ((rows, a), (floors, b)):
                result = dict(energy_distance=energy(draws, e), sliced_w2_sq=sliced(draws, e, v))
                if d == "mixture":
                    delta = truth[obs] - o.locations[:, obs]
                    posterior = softmax(-0.5 * (delta * np.linalg.solve(coo, delta.T).T).sum(1))[1]
                    centers = o.locations[:, h] + delta @ gain.T
                    fraction = cdist(draws, centers).argmin(1).mean()
                    result.update(
                        probability=posterior,
                        nearest_component=fraction,
                        probability_mse=(fraction - posterior) ** 2,
                        expected_brier=(fraction - posterior) ** 2 + posterior * (1 - posterior),
                    )
                records.append(result)

    def med(r):
        return {key: np.median([row[key] for row in r if row[key] is not None]) for key in r[0]}

    summary, noise = med(rows), med(floors)
    out = dict(
        median=summary,
        noise_floor=noise,
        records=rows,
        exact_records=floors,
        draws=k,
        mask_hash=digest(m),
    )
    if d == "gaussian":
        noise["mean"] = 1 / k
        excess = {key: summary[key] - noise[key] for key in summary if key != "variance"}
        # Simulate whole-record rank histograms under the exact law, preserving within-block dependence.
        totals = np.zeros((2000, k + 1), dtype=np.int32)
        for block in base:
            counts = np.zeros((k + 1, k + 1), np.int32)
            np.add.at(counts, (np.arange(k + 1)[:, None], block), 1)
            totals += counts[rng.integers(k + 1, size=len(totals))]
        ri = np.abs(ranks / ranks.sum() - 1 / (k + 1)).sum()
        p99 = np.quantile(np.abs(totals / ranks.sum() - 1 / (k + 1)).sum(1), 0.99)
        out.update(
            excess=excess,
            rank_histogram=ranks,
            rank_index=ri,
            exact_p99=p99,
            passed=max(excess.values()) <= 0.05 and 0.90 <= summary["variance"] <= 1.10 and ri < p99,
        )
    return out


def guide_weight(d, s, mode, net):
    if not mode.endswith("guidance"):
        return 1
    folder = ROOT / "weights" / d / str(s) / mode
    x, m = valset(d, 256)
    scores = []
    for w in [1, 2, 4, 8]:
        vals = []
        for c, mask in m.items():

            def trial():
                seed = seedof("weight", d, s, c)
                z = eval_cache(net, x, mask, 19, seed, mode, w, folder / f"{c}_{w}")
                return dict(score=validation_crps(x, mask, z))

            vals.append(cached(folder / f"{c}_{w}.json", trial)["score"])
            clear_cache(folder / f"{c}_{w}")
        scores.append((float(np.mean(vals)), w))
    winner = min(scores)[1]
    fixed(folder / "chosen.json", dict(w=winner, scores=scores))
    return winner


def prior_eval(d, s, name, net):
    folder = ROOT / "fidelity" / d / str(s)

    def run():
        a = prior_draws(net, d, 4096, seedof("prior-eval", d, s)).reshape(4096, -1)
        b = population(d, 4096, "exact-prior").reshape(4096, -1)
        o = oracle(d, 17)
        cov = o.covariance.copy()
        if d == "student_t":
            cov *= 5 / 3
        if d == "mixture":
            cov += np.outer(o.locations[1], o.locations[1])
        estimate = np.cov(a, rowvar=False)
        npfile(folder / (name + "_covariance.npz"), estimate=estimate, exact=cov, mean=a.mean(0))
        return dict(
            n=4096,
            mean_norm=np.linalg.norm(a.mean(0)),
            relative_covariance_error=np.linalg.norm(estimate - cov) / np.linalg.norm(cov),
            sliced_w2_sq=sliced(a, b, directions(np.random.default_rng(429), 256)),
        )

    cached(folder / (name + "_prior.json"), run)


def wp2(d, s):
    folder = ROOT / "fidelity" / d / str(s)
    for source in ("diffusion", "prior"):
        if d != "gaussian":
            alt = load_model(d, s, source)
            guide_weight(d, s, ("prior_" if source == "prior" else "") + "guidance", alt)
            del alt
        net = load_model(d, s, source)
        prior_eval(d, s, source, net)
        for mode in SAMPLERS:
            if source_for(mode) != source or (d != "gaussian" and mode != "direct"):
                continue
            w = guide_weight(d, s, mode, net)
            for c in FID:
                item = folder / mode / c

                def compare():
                    x = population(d, 200, "fidelity-" + c)
                    mask = case_mask(x.shape, c, "WP2-" + d)
                    z = eval_cache(net, x, mask, 256, seedof("WP2", d, s, c), mode, w, item)
                    return dict(**fidelity(d, s, c, x, mask, z), weight=w)

                r = cached(item.with_suffix(".json"), compare)
                clear_cache(item)
                print(
                    f"{d} s{s} {mode} {c} | {r['median']} | Gaussian bar {r.get('passed', 'not applicable')}"
                )


def legacy():
    def run():
        x = population("legacy", 512, "legacy-eval")
        mask = case_mask(x.shape, "entry50", "legacy")
        return {
            name: benchmark_score(
                x, mask, z, np.arange(len(x)), data("legacy")["scale"], position_strata(mask)
            )["metrics"]
            for name, z in [
                ("exact", oracle("legacy", 17).sample(mask * x, mask, 39)),
                ("diffusion", predict(load_model("legacy", 17, "diffusion"), x, mask, 39, 17)),
            ]
        }

    print(cached(ROOT / "fidelity/legacy.json", run))


def features(x, m):
    h = m == 0

    def corr(a, b):
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1)).clip(1e-15)

    panel = {}
    for i, hid in enumerate(h):
        vals = x[:, i, hid]
        if not vals.size:
            continue
        panel[f"mean_{i}"] = vals.mean(1)
        panel[f"range_{i}"] = np.ptp(vals, axis=1)
    lag = h[:, 1:] & h[:, :-1]
    if lag.sum() > 1:
        panel["lag_one"] = corr(x[:, :, :-1][:, lag], x[:, :, 1:][:, lag])
    i, j = (1, 10) if x.shape[1] == 12 else (0, 1)
    common = h[i] & h[j]
    if common.sum() > 1:
        panel["cross_channel"] = corr(x[:, i, common], x[:, j, common])
    for tag, edge in [("start", h[:, 1:] & ~h[:, :-1]), ("end", h[:, :-1] & ~h[:, 1:])]:
        if edge.any():
            panel[tag + "_jump"] = abs(np.diff(x, axis=-1)[:, edge]).mean(1)
    if x.shape[1] == 12:
        # The two WP6 lead pairs are already represented by per-channel means and ranges.
        panel["joint_baseline"] = panel["mean_1"] * panel["mean_10"]
        panel["joint_range"] = panel["range_6"] * panel["range_10"]
    power = (np.abs(np.fft.rfft(x * h, axis=2)) ** 2).mean(1)
    for j, band in enumerate(np.array_split(power[:, 1:], 3, axis=1)):
        panel[f"power_{j}"] = band.mean(1)
    block = x[:, h]
    down = np.stack([part.mean(1) for part in np.array_split(block, min(64, block.shape[1]), axis=1)], 1)
    return list(panel), np.column_stack(list(panel.values())).astype(float), down


def auc(a, b):
    u = np.empty(len(a))
    v = np.empty(len(a))
    for i, (train, val) in enumerate(KFold(5, shuffle=True, random_state=1702).split(a)):
        clf = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, early_stopping=False, random_state=i
        )
        clf.fit(np.vstack([a[train], b[train]]), np.repeat([0, 1], len(train)))
        u[val] = clf.predict_proba(a[val])[:, 1]
        v[val] = clf.predict_proba(b[val])[:, 1]
    return float(roc_auc_score(np.repeat([0, 1], len(a)), np.r_[u, v]))


def diagnostic(a, b, mask, groups):
    key, x, dx = features(a, mask)
    _, y, dy = features(b, mask)
    raw = auc(np.c_[x, dx], np.c_[y, dy])
    _, idx, count = np.unique(groups, return_inverse=True, return_counts=True)

    def reduce(f):
        return np.array([np.bincount(idx, weights=t) for t in f.T]).T

    xx, yy, x2, y2 = map(reduce, (x, y, x * x, y * y))

    def calculate(w):
        w = w / (w @ count)[:, None]
        l, r = w @ xx, w @ yy
        lv = (w @ x2 - l * l).clip(1e-20)
        rv = (w @ y2 - r * r).clip(1e-20)
        return np.stack([(r - l) / np.sqrt((lv + rv) / 2), rv / lv], axis=1)

    smd, vr = calculate(np.ones((1, len(count))))[0]
    rng = np.random.default_rng(331)
    boot = calculate(
        rng.multinomial(len(count), np.full(len(count), 1 / len(count)), 2000).astype(float)
    )
    return dict(
        n=len(x),
        raw_auc=raw,
        auc=max(raw, 1 - raw),
        features=key,
        smd=smd,
        variance_ratio=vr,
        intervals=np.quantile(boot, [0.025, 0.975], axis=0),
        passed=abs(raw - 0.5) <= 0.05 and max(abs(smd)) <= 0.1 and min(vr) >= 0.85 and max(vr) <= 1.15,
    )


def wp3(d, mode):
    s = 17
    folder = ROOT / "selection" / d / mode
    source = source_for(mode)
    net = load_model(d, s, source)
    w = guide_weight(d, s, mode, net)
    x, masks = valset(d, 256)
    a = data(d)
    vi = np.random.default_rng(CFG["validation_seed"]).choice(len(a["validation"]), 256, replace=False)
    groups = a["validation_groups"][vi]
    rid = np.random.default_rng(2718).choice(len(a["validation"]), 2000, replace=False)
    real = a["validation"][rid]
    prior = [prior_draws(net, d, 2000, seedof("check", d, source, i)) for i in [0, 1]]
    results = {}
    for c, m in masks.items():

        def cell():
            path = folder / c
            z = eval_cache(net, x, m, 19, seedof("V", d, c), mode, w, path / "score")
            record = np.array([validation_crps(t[None], u[None], v[None]) for t, u, v in zip(x, m, z)])
            shared = np.repeat(m[:1], len(real), 0)
            names = {
                "prior_vs_validation": diagnostic(real, prior[0], m[0], a["validation_groups"][rid])
            }
            for label, orig, grp in [
                ("coherence", prior[0], np.arange(2000)),
                ("accuracy", real, a["validation_groups"][rid]),
            ]:
                rebuilt = eval_cache(
                    net, orig, shared, 1, seedof("gibbs", d, c, label), mode, w, path / label, 128
                )[:, 0]
                names[label] = diagnostic(orig, rebuilt, m[0], grp)
            _, L, u = features(prior[0], m[0])
            _, R, v = features(prior[1], m[0])
            control = auc(np.c_[L, u], np.c_[R, v])
            return dict(
                **names,
                negative_control=control,
                valid=abs(control - 0.5) <= 0.02,
                crps=record,
                mask=digest(m),
                fixed_mask=digest(m[0]),
            )

        results[c] = cached(folder / (c + ".json"), cell)
        for key in ["score", "coherence", "accuracy"]:
            clear_cache(folder / c / key)
        print(
            f"{d} {mode} {c} | fair CRPS {np.mean(results[c]['crps']):.6g} | coherence AUC {results[c]['coherence']['auc']:.4f} | control {results[c]['negative_control']:.4f}"
        )
    values = np.mean([r["crps"] for r in results.values()], axis=0)
    fixed(
        folder / "summary.json",
        dict(
            method=mode,
            weight=w,
            values=values,
            groups=np.unique(groups, return_inverse=True)[1],
            crps=values.mean(),
            auc=max(r["coherence"]["auc"] for r in results.values()),
            eligible=all(r["valid"] and r["coherence"]["passed"] for r in results.values()),
            controls=all(r["valid"] for r in results.values()),
        ),
    )


def cost(mode):
    return 250 if mode.endswith("repaint") else 50


def choose():
    table = {}
    for mode in SAMPLERS:
        measured = {d: read(ROOT / "selection" / d / mode / "summary.json") for d in MEASURED}
        gaussian = [
            read(ROOT / "fidelity/gaussian" / str(s) / mode / (c + ".json"))
            for s in SEEDS[:3]
            for c in FID
        ]
        table[mode] = dict(
            gaussian_passes=sum(a["passed"] for a in gaussian),
            nfe=cost(mode),
            eligible=all(a["passed"] for a in gaussian)
            and all(b["eligible"] for b in measured.values()),
            worst_auc=max(b["auc"] for b in measured.values()),
            datasets=measured,
        )

    def rank(choices):
        points = dict.fromkeys(choices, 0)
        for d in MEASURED:
            for m in choices:
                row = table[m]["datasets"][d]
                for n in choices:
                    if n == m:
                        continue
                    alt = table[n]["datasets"][d]
                    check(alt["groups"] == row["groups"], "Unpaired validation records.")
                    delta = contrast(row["values"], alt["values"], row["groups"], 2000, 31415)
                    lo, hi = delta["group_bootstrap95"]
                    points[m] += float(lo > 0) + 0.5 * float(lo <= 0 <= hi)
        return sorted(
            choices, key=lambda m: (points[m], cost(m), int(m.endswith("guidance")), SAMPLERS.index(m))
        ), points

    eligible = [m for m in table if table[m]["eligible"]]
    ordered, scores = rank(SAMPLERS)
    proposal = rank(eligible)[0][0] if eligible else min(ordered, key=lambda m: table[m]["worst_auc"])
    for m in ordered:
        r = table[m]
        r["rank_points"] = scores[m]
        print(
            f"{m:18s} | rank sum {scores[m]:.1f} | Gaussian {r['gaussian_passes']}/12 | worst AUC {r['worst_auc']:.4f} | eligible {r['eligible']}"
        )
    decision = dict(
        benchmark=ordered[0],
        proposal=proposal,
        eligible=eligible,
        table=table,
        ecg_extension=consent()["mnar"] and gates()["ptbxl"]["verdict"] != "stop_mnar",
    )
    fixed(ROOT / "selection/decision.json", decision)
    return native(decision)


import tempfile

CONFIG_CASES = ["entry", "block", "blackout"]


def design_cases(d):
    return [
        p + str(v)
        for p in CONFIG_CASES
        for v in ([10, 30, 50, 70, 90] if d in MEASURED else [10, 50, 90])
    ]


def methods(d, part):
    return (
        [*CLASSICAL, "regressor", "ae", "vae", "diffusion"]
        + (["csdi"] if part != "grid" else [])
        + (["exact"] if d in CONTROL else [])
    )


def library(d):
    c, t = (12, 1000) if d == "ptbxl" else (4, 64)
    h = round(t * 0.30)
    # The fourth of eight prespecified gaps is the query window.
    out = np.ones((8, c, t), np.float32)
    for i, j in enumerate(np.linspace(0, t - h, 8).round().astype(int)):
        out[i, :, j : j + h] = 0
    return out


QINDEX = 3


def qstats(x, d, key="primary", visible=False, window=QINDEX):
    pick = library(d)[window, 0] == (1 if visible else 0)
    i, j = ((1, 10) if key == "primary" else (6, 10)) if d == "ptbxl" else (0, 1)
    stat = np.mean if key == "primary" else np.ptp
    return np.stack([stat(x[..., p, :][..., pick], axis=-1) for p in (i, j)], axis=-1)


def queryspec(d, key):
    x = data(d)["validation"]
    val = qstats(x, d, key)
    quant = 0.5 if key == "primary" else 0.75
    vis = np.array(
        [np.quantile(qstats(x, d, "primary", True, j), [0.25, 0.5, 0.75], axis=0) for j in range(8)]
    )
    offsets = np.where(library(d)[QINDEX, 0] == 0)[0]
    return native(
        dict(
            dataset=d,
            key=key,
            query_index=QINDEX,
            window_inclusive=[int(offsets[0]), int(offsets[-1])],
            statistics="mean II and V5"
            if d == "ptbxl" and key == "primary"
            else ("range V1 and V5" if d == "ptbxl" else "mean channels 0 and 1"),
            mask_hash=digest(library(d)),
            threshold=np.quantile(val, quant, axis=0),
            edges=np.quantile(val, [0.25, 0.5, 0.75], axis=0),
            visible_edges=vis,
        )
    )


def event(a, spec):
    return (a > np.array(spec["threshold"])).all(axis=-1)


def query_audit(choice):
    d = "ptbxl"
    a = data(d)
    mode = choice["proposal"]
    w = choice["table"][mode]["datasets"][d]["weight"]
    net = load_model(d, 17, source_for(mode))
    prior = prior_draws(net, d, 4096, seedof("audit-prior"))
    val = a["validation"]
    x = valset(d, 256)[0]
    mask = np.broadcast_to(library(d)[QINDEX], x.shape).copy()
    pred = eval_cache(net, x, mask, 19, seedof("audit-val"), mode, w, ROOT / "audit_temp")
    out = {}
    for key in ("primary", "secondary"):
        spec = queryspec(d, key)
        sets = {
            k: qstats(values, d, key).reshape(-1, 2)
            for k, values in [
                ("train", a["train"]),
                ("validation", val),
                ("prior", prior),
                ("conditional", pred),
            ]
        }
        freq = {k: event(v, spec).mean() for k, v in sets.items()}
        ks = [stats.ks_2samp(sets["prior"][:, i], sets["validation"][:, i]).statistic for i in range(2)]
        delta = freq["prior"] - freq["validation"]
        rng = np.random.default_rng(725)
        _, ix, cnt = np.unique(a["validation_groups"], return_inverse=True, return_counts=True)
        hit = np.bincount(ix, weights=event(sets["validation"], spec))
        ix = rng.integers(len(cnt), size=(2000, len(cnt)))
        boot = rng.binomial(4096, freq["prior"], 2000) / 4096 - hit[ix].sum(1) / cnt[ix].sum(1)
        out[key] = dict(
            spec=spec,
            frequency=freq,
            ks=ks,
            difference=delta,
            interval=np.quantile(boot, [0.025, 0.975]),
            interpretable=max(ks) <= 0.1 and abs(delta) <= 0.05,
            qq={k: np.quantile(v, np.arange(1, 100) / 100, axis=0) for k, v in sets.items()},
        )
        print(
            key,
            "| KS",
            ks,
            "| prior minus validation",
            delta,
            "| interpretable",
            out[key]["interpretable"],
        )
    return out


def make_indices(d):
    if d in MEASURED:
        count = read(archive(d) / "cohort.json")["counts"]["test"]
        return np.random.default_rng(seedof("subset", d)).choice(count, 512, replace=False)
    return np.arange(512)


def bundle_index():
    idx = {}
    for d in (*MEASURED, *CONTROL):
        p = ROOT / "masks" / f"{d}.npz"
        ids = make_indices(d)
        shape = (512, *data(d)["train"].shape[1:])
        masks = {
            c: case_mask(shape, c, "benchmark-" + (d if d in MEASURED else "controls")).astype(bool)
            for c in design_cases(d)
        }
        if not p.exists():
            npfile(p, ids=ids, **masks)
        with np.load(p) as existing:
            check(
                np.array_equal(ids, existing["ids"])
                and all(np.array_equal(existing[c], m) for c, m in masks.items()),
                "Mask or subset drift.",
            )
        idx[d] = dict(
            indices=digest(ids), masks={c: digest(m) for c, m in masks.items()}, archive=file_hash(p)
        )
    return idx


def locker():
    for task in REQUIRED:
        done(task)
    choice = choose()
    audits = cached(
        ROOT / "audit.json",
        lambda: query_audit(choice)
        if choice["ecg_extension"]
        else dict(skipped="G1 decision or student opt-out"),
    )
    clear_cache(ROOT / "audit_temp")
    model_hash = {}
    for d in (*MEASURED, *CONTROL):
        for s in members(d):
            for m in ("diffusion", "prior", "regressor", "ae", "vae", "csdi"):
                folder = modeldir(d, s, m)
                meta = read(folder / "done.json")
                check(
                    meta["config"] == cfg(d, s, m) and file_hash(folder / "best.pt") == meta["sha256"],
                    "Changed model " + str(folder),
                )
                model_hash[f"{d}/{s}/{m}"] = meta["sha256"]
    weights = {}
    for d in CONTROL:
        for s in members(d):
            mode = choice["benchmark"]
            path = ROOT / "weights" / d / str(s) / mode / "chosen.json"
            weights[f"{d}/{s}"] = read(path)["w"] if mode.endswith("guidance") else 1
    # Validation-only classical selection on the five core cases, including rates absent from G1.
    classical_choices = {}
    for d in MEASURED:
        x = valset(d, 256)[0]
        for c in CORE:
            mask = case_mask(x.shape, c, "classical-validation-" + d)
            vals = {m: validation_crps(x, mask, classical(d, m, x * mask, mask)) for m in CLASSICAL}
            classical_choices[d + "/" + c] = dict(scores=vals, best=min(vals, key=vals.get))
    design = dict(
        version=VERSION,
        control_release=CONTROL_ROOT.name,
        review=gates(),
        selection=choice,
        weights=weights,
        models=model_hash,
        query=audits,
        gaussian=queryspec("gaussian", "primary"),
        gamma=GAMMA,
        prior_reference="train",
        classical=classical_choices,
        subsets=bundle_index(),
        seeds={d: list(members(d)) for d in (*MEASURED, *CONTROL)},
        core=CORE,
        cases={d: design_cases(d) for d in (*MEASURED, *CONTROL)},
        rows={
            p: methods(d, p) for p, d in [("grid", "gas"), ("core", "ptbxl"), ("controlled", "gaussian")]
        },
        draws=39,
        grid_n=256,
        core_n=512,
        selection_metric="validation fair CRPS",
        statistics="2000 paired group resamples, two-sided seed t, Holm within dataset and contrast over five core cases",
        metrics="MSE, fair MSE, median MAE, native errors, fair CRPS, fair energy, coverage and width, rank histogram, spread, W1, boundary errors",
        contrasts=["validation-best classical", "regressor", "csdi"],
        rules=file_hash(Path("rules.txt")),
    )
    root = ROOT / "protocol"
    design["csdi_revision"] = "7f24a436f08d98853a6b43d4f7f04e5a65ecdf27"
    design["g1_choice"] = consent()
    design["interval_order_statistics"] = {"50": [10, 30], "80": [4, 36], "90": [2, 38]}
    design["sampler_panel"] = {
        d: {
            m: {
                c: {
                    k: v
                    for k, v in read(ROOT / "selection" / d / m / (c + "50.json")).items()
                    if k in ["coherence", "negative_control", "valid", "mask", "fixed_mask"]
                }
                for c in CASES
            }
            for m in SAMPLERS
        }
        for d in MEASURED
    }
    fixed(root / "design.json", design)
    save(root / "preflight.json", dict(design=file_hash(root / "design.json"), release=VERSION))
    text = [
        "# Evaluation protocol",
        "",
        f"Release {VERSION}",
        f"Design SHA-256 {file_hash(root / 'design.json')}",
        "",
        "The attached design.json records all folds, masks, retained models, validation results and query thresholds. rules.txt contains the prespecified tests and interpretation rules.",
        f"Benchmark sampler: {choice['benchmark']}. Proposal: {choice['proposal']}. Eligible proposals: {choice['eligible']}.",
        f"ECG sensitivity study enabled: {choice['ecg_extension']}.",
        "",
        "Core: 512 records, five seeds, five cases. Grid: 256 records, seed 17. Controlled: 512 records, three seeds. All stochastic methods use 39 draws.",
        "Primary contrasts: fair CRPS against the validation-best classical method, the regressor and CSDI. No selection on test.",
    ]
    for d, r in gates().items():
        text.append(f"{d}: {r['selected']}, {r['verdict']}.")
    for k, v in audits.items():
        if isinstance(v, dict):
            text.append(
                f"{k}: KS {v['ks']}, frequency difference {v['difference']:.5f}, interpretable {v['interpretable']}."
            )
    if not choice["eligible"]:
        text.append(
            "No eligible proposal. Only the real-reference population bounds support interpretation on PTB-XL."
        )
    for mode, item in choice["table"].items():
        text.append(
            f"{mode}: eligible {item['eligible']}, maximum AUC {item['worst_auc']:.4f}, Gaussian {item['gaussian_passes']}/12, NFE {item['nfe']}."
        )
    text.append(
        "A failed prior audit excludes interpretation of the corresponding model-reference bounds. All ECG mechanisms are simulated."
    )
    (root / "PROTOCOL.md").write_text("\n".join(text) + "\n")
    print("\n".join(text), root, sep="\n")
    print(
        "Read these decisions before approving notebook 20. The calibration and test arrays remain closed."
    )


def sign():
    root = ROOT / "protocol"
    print((root / "PROTOCOL.md").read_text())
    manifest = read(root / "preflight.json")
    check(
        manifest == dict(design=file_hash(root / "design.json"), release=VERSION),
        "The protocol changed.",
    )
    if (root / "lock.json").exists():
        locked()
        print("Existing approval verified.")
        return
    if os.environ.get("AUTHORIZE") != "yes":
        print(
            "Review only. To record approval, select the checkbox, enter the author identity and rerun this cell."
        )
        return
    name = os.environ.get("AUTHOR_NAME", "").strip()
    email = os.environ.get("AUTHOR_EMAIL", "").strip()
    check(
        name and "@" in email and not any(i in name + email for i in ["\n", "<", ">"]),
        "Supply the author name and email for this private protocol record.",
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)

        def git(*args):
            return subprocess.check_output(["git", "-C", tmp, *args], text=True).strip()

        git("init", "-q")
        git("config", "user.name", name)
        git("config", "user.email", email)
        for item in ["PROTOCOL.md", "design.json"]:
            (p / item).write_bytes((root / item).read_bytes())
        for item in ["release.zip", "rules.txt"]:
            (p / item).write_bytes(Path(item).read_bytes())
        (p / "APPROVAL.txt").write_text(
            f"Approved by {name} at {stamp()} UTC. Design {manifest['design']}."
        )
        git("add", ".")
        git("commit", "-qm", "Freeze validation decisions and test design before evaluation")
        head = git("rev-parse", "HEAD")
        git("bundle", "create", str(p / "protocol.bundle"), "HEAD")
        (root / "protocol.bundle").write_bytes((p / "protocol.bundle").read_bytes())
        fixed(
            root / "lock.json",
            dict(**manifest, commit=head, bundle=file_hash(root / "protocol.bundle"), approved=stamp()),
        )
    locked()
    print("Protocol approved in the isolated Drive bundle.", head)


@lru_cache(None)
def locked():
    root = ROOT / "protocol"
    receipt = read(root / "lock.json")
    check(
        receipt["release"] == VERSION
        and receipt["design"] == file_hash(root / "design.json")
        and receipt["bundle"] == file_hash(root / "protocol.bundle"),
        "Invalid protocol lock.",
    )
    with tempfile.TemporaryDirectory() as tmp:

        def git(*args):
            return subprocess.check_output(["git", "-C", tmp, *args])

        git("init", "-q")
        git("fetch", "-q", str(root / "protocol.bundle"), "HEAD")
        check(git("rev-parse", "FETCH_HEAD").decode().strip() == receipt["commit"], "Commit mismatch.")
        for item, path in [
            ("release.zip", Path("release.zip")),
            ("design.json", root / "design.json"),
            ("rules.txt", Path("rules.txt")),
            ("PROTOCOL.md", root / "PROTOCOL.md"),
        ]:
            check(
                git("show", "FETCH_HEAD:" + item) == path.read_bytes(),
                "Committed protocol differs from current inputs.",
            )
    q = read(root / "design.json")
    check(
        q["review"] == gates() and q["control_release"] == CONTROL_ROOT.name,
        "Wrong validation evidence or controls.",
    )
    return q


@lru_cache(2)
def train_cov(d):
    return channel_covariance(data(d)["train"])


def classical(d, name, y, m):
    train = data(d)["train"]
    if name == "knn":
        return complete_knn(train, y, m)
    if name == "ccr":
        return ccr_samples(train_cov(d), y, m, classical(d, "interpolation", y, m))
    return classical_samples(name, train, y, m)


def authorize_model(d, s, name):
    q = locked()
    folder = modeldir(d, s, name)
    check(
        q["models"][f"{d}/{s}/{name}"] == read(folder / "done.json")["sha256"],
        "Checkpoint differs from lock.",
    )
    return load_model(d, s, name)


def stage_test():
    q = locked()
    for d in (*MEASURED, *CONTROL):
        p = ROOT / "private" / d
        item = p / "snapshot.json"
        if item.is_file():
            check(read(item)["sha256"] == file_hash(p / "folds.npz"), "Invalid staged archive.")
            continue
        a = data(d)
        if d in MEASURED:
            with np.load(archive(d) / "cohort.npz", allow_pickle=False) as f:
                x, g = f["test"], f["test_groups"]
                check(
                    np.isfinite(x).all()
                    and len(x) == len(g)
                    and not set(g) & (set(a["train_groups"]) | set(a["validation_groups"])),
                    "Invalid test partition.",
                )
                if d == "ptbxl" and q["selection"]["ecg_extension"]:
                    cal, cg = f["calibration"], f["calibration_groups"]
                    check(
                        not set(cg) & (set(g) | set(a["train_groups"]) | set(a["validation_groups"])),
                        "Overlapping patient groups.",
                    )
                    for key, meta in q["query"].items():
                        spec = meta["spec"]
                        b, grp, _, _ = deploy(cal, cg, spec, "cell60", 99404)
                        npfile(p / (key + "_deployment.npz"), features=b, groups=grp)
        else:
            x = population(d, 512, "benchmark-test")
            g = np.arange(len(x))
        check(digest(make_indices(d)) == q["subsets"][d]["indices"], "Subset mismatch.")
        npfile(p / "folds.npz", x=x, groups=g)
        fixed(
            item,
            dict(
                release=VERSION,
                sha256=file_hash(p / "folds.npz"),
                count=len(g),
                lock=read(ROOT / "protocol/lock.json")["commit"],
            ),
        )
        print(f"{d} | {len(x)} test records | frozen evaluation copy saved")


def heldout(d, full=False):
    lock = locked()
    root = ROOT / "private" / d
    path = ROOT / "masks" / f"{d}.npz"
    meta = read(root / "snapshot.json")
    check(
        meta["lock"] == read(ROOT / "protocol/lock.json")["commit"]
        and file_hash(root / "folds.npz") == meta["sha256"],
        "Snapshot mismatch.",
    )
    check(file_hash(path) == lock["subsets"][d]["archive"], "Changed mask or subset.")
    with np.load(root / "folds.npz", allow_pickle=False) as f, np.load(path) as cache:
        ids = cache["ids"]
        x, g = f["x"], f["groups"]
        masks = {c: cache[c].astype(np.float32) for c in design_cases(d)}
    return (x, g, masks) if full else (x[ids], g[ids], masks)


def gap_sums(x, m, z, mark):
    st = position_strata(m, mark)
    hidden = m == 0
    err = (z.mean(axis=1, dtype=np.float64) - x)[hidden] ** 2
    spread = z.std(1, ddof=1)[hidden] if z.shape[1] > 1 else np.zeros_like(err)
    rows = np.repeat(np.arange(len(x)), hidden.sum((1, 2)))
    code = np.minimum(7, np.floor(np.log2(st["gap"])).astype(int)) * 2 + (st["visible_channels"] > 0)

    def aggregate(w):
        return np.bincount(16 * rows + code, weights=w, minlength=16 * len(x)).reshape(len(x), 16)

    result = dict(positions=aggregate(None), squared=aggregate(err), spread=aggregate(spread))
    if mark:
        sel = st["determined"]
        result["determined_n"] = int(sel.sum())
        result["determined_mse"] = err[sel].mean() if sel.any() else None
    return result


def evaluate(d, s, kind_, c, name, x, g, m):
    path = ROOT / "evaluation" / d / str(s) / kind_ / c
    final = path / (name + ".json")
    tag = dict(
        dataset=d,
        seed=s,
        part=kind_,
        case=c,
        method=name,
        mask_hash=digest(m),
        lock=file_hash(ROOT / "protocol/lock.json"),
    )
    if final.is_file():
        check(read(final)["tag"] == tag, "Conflicting completed scores.")
        return
    k = 39 if name in ("exact", "csdi", "diffusion", "vae") else 1
    seed = seedof("benchmark", d, s, c, name)
    mode = "direct"
    w = 1
    nfe = 0
    if name not in (*CLASSICAL, "exact"):
        if name == "diffusion":
            mode = locked()["selection"]["benchmark"]
            w = (
                locked()["selection"]["table"][mode]["datasets"][d]["weight"]
                if d in MEASURED
                else locked()["weights"][f"{d}/{s}"]
            )
            net = authorize_model(d, s, source_for(mode))
            nfe = cost(mode) * k
        else:
            net = authorize_model(d, s, name)
            if name == "csdi":
                mode = "csdi"
            nfe = k * (net.num_steps if mode == "csdi" else 1)
    start = time.monotonic()
    temp = path / name
    partial = any(temp.glob("*.npz"))
    if name in CLASSICAL:
        z = classical(d, name, x * m, m)
    elif name == "exact":
        z = oracle(d, seed).sample(x * m, m, k)
    else:
        z = eval_cache(net, x, m, k, seed, mode, w, temp)
    elapsed = time.monotonic() - start
    mark = d == "ptbxl" and gates()[d]["mark"]
    scale = data(d)["scale"]

    def score(y, mask, draw, sd, limb=False):
        return benchmark_score(y, mask, draw, g, sd, position_strata(mask, limb))

    out = score(x, m, z, scale, mark)
    out.update(
        tag=tag,
        nfe=nfe,
        mode=mode,
        w=w,
        seconds_per_record=None if partial else elapsed / len(x),
        group_indices=np.unique(g, return_inverse=True)[1],
        gap=gap_sums(x, m, z, mark),
    )
    if d == "gas":
        out.update(groups20=np.unique(grouped(g), return_inverse=True)[1])
    if d == "ptbxl":
        for group, sl in [("limb", slice(0, 6)), ("precordial", slice(6, None))]:
            sub = score(x[:, sl], m[:, sl], z[:, :, sl], scale[:, sl], mark and group == "limb")
            sub["gap"] = gap_sums(x[:, sl], m[:, sl], z[:, :, sl], mark and group == "limb")
            out[group] = sub
    if (
        kind_ == "core"
        and s == 17
        and c in ("entry50", "block50", "blackout50")
        and name in ("diffusion", "interpolation", "csdi")
    ):
        npfile(path / (name + "_examples.npz"), truth=x[:4], visible=m[:4], draws=z[:4])
    save(final, out)
    clear_cache(temp)
    print(
        f"{d} s{s} {kind_} {c} {name} | n={len(g)} K={k} | fair CRPS {out['metrics']['fair_crps']:.7f}"
    )


def run_eval(d, s, part, subset="all"):
    x, g, masks = heldout(d)
    n = 256 if part == "grid" else 512
    for c in CORE if part == "core" else design_cases(d):
        for method in methods(d, part):
            if subset == "csdi" and method != "csdi":
                continue
            if subset == "rest" and method == "csdi":
                continue
            evaluate(d, s, part, c, method, x[:n], g[:n], masks[c][:n])


def qcell(a, spec):
    e = np.asarray(spec["edges"])
    return np.searchsorted(e[:, 0], a[..., 0], side="left") * 4 + np.searchsorted(
        e[:, 1], a[..., 1], side="left"
    )


def phipanel(x, spec):
    parts = []
    for j, edges in enumerate(spec["visible_edges"]):
        q = qstats(x, spec["dataset"], "primary", True, j)
        z = (q[:, None, :] > np.asarray(edges)).reshape(len(x), 6)
        parts.append(np.column_stack([np.ones(len(x)), z]))
    return np.stack(parts, axis=1)


def mechanism(x, spec, kind):
    d = spec["dataset"]
    q = qstats(x, d, spec["key"])
    if kind in ("cell30", "cell60"):
        score = (2 * event(q, spec).astype(float) - 1) * int(kind[-2:]) / 100
    elif kind == "smooth":
        score = 0.6 * np.tanh(q.sum(1))
    elif kind == "visible":
        # The two windows with opposite assignments share a visible prefix or suffix.
        pair = (library(d)[QINDEX, 0] * library(d)[QINDEX + 1, 0]).astype(bool)
        score = 0.6 * np.tanh(x[:, 0, pair].mean(1))
        p = np.full((len(x), 8), 1 / 8)
        p[:, QINDEX] += score / 8
        p[:, QINDEX + 1] -= score / 8
        return p
    elif kind == "amplitude":
        amp = qstats(x, d, "secondary").mean(1)
        score = 0.6 * np.tanh(amp - 1.0)
    else:
        check(kind == "independent", "Unknown mechanism.")
        score = np.zeros(len(x))
    return (1 + score[:, None] * np.array([1, 1, 1, 1, -1, -1, -1, -1])) / 8


def deploy(x, groups, spec, kind, seed):
    p = mechanism(x, spec, kind)
    choice = (np.random.default_rng(seed).random((len(x), 1)) > np.cumsum(p, axis=1)).sum(1).clip(max=7)
    # Only visible coordinates enter the deployment moments.
    masked = x * library(spec["dataset"])[choice]
    contribution = np.zeros((len(x), 8, 7))
    contribution[np.arange(len(x)), choice] = phipanel(masked, spec)[np.arange(len(x)), choice]
    truth = np.average(event(qstats(x, spec["dataset"], spec["key"]), spec), weights=p[:, QINDEX])
    return contribution.reshape(len(x), -1), np.unique(groups, return_inverse=True)[1], truth, choice


def bands(b, g, seed):
    target = b.mean(0)
    _, idx, counts = np.unique(g, return_inverse=True, return_counts=True)
    check(len(counts) > 1, "Insufficient groups.")
    rng = np.random.default_rng(seed)
    if len(counts) == len(b):
        # Multinomial draws over identical rows reproduce the empirical bootstrap exactly.
        z, freq = np.unique(b, axis=0, return_counts=True)
        boot = rng.multinomial(len(b), freq / len(b), size=2000) @ z / len(b)
    else:
        total = np.zeros((len(counts), b.shape[1]))
        np.add.at(total, idx, b)
        weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), 2000).astype(float)
        boot = weights @ total / (weights @ counts)[:, None]
    se = boot.std(0, ddof=1)
    active = se > 1.0e-12
    crit = np.quantile(np.max(abs(boot[:, active] - target[active]) / se[active], axis=1), 0.95)
    hoeff = np.full_like(se, np.sqrt(np.log(2 * len(se) / 0.05) / 2 * np.sum((counts / len(b)) ** 2)))
    return (target, se * crit, hoeff)


def counts_for(label, event_flags, J):
    return np.stack(
        [np.bincount(label, weights=event_flags, minlength=J), np.bincount(label, minlength=J)]
    ) / len(label)


def measure(x, spec, partition="query", project=None, J=16):
    q = qstats(x, spec["dataset"], spec["key"])
    lab = qcell(q, spec)
    if partition == "augmented":
        above = qstats(x, spec["dataset"], "primary", True)[..., 0] > spec["visible_edges"][QINDEX][1][0]
        lab = 2 * lab + above
        J = 32
    if partition == "random":
        lab = project(x)
    mat = np.zeros((8, 7, J))
    features = phipanel(x, spec)
    for j in range(8):
        for i in range(7):
            mat[j, i] = np.bincount(lab, weights=features[:, j, i], minlength=J) / len(x)
    return mat, counts_for(lab, event(q, spec), J)


def mechanism_lp(matrix, band, gamma, rule):
    check(gamma >= 1, "Gamma must be at least one.")
    j = matrix.shape[-1]
    target, radius, hoeff = band
    lhs = np.zeros((56, j * 8))
    for i in range(8):
        lhs[7 * i : 7 * i + 7, i::8] = matrix[i]
    if rule == "box":
        lhs, target, radius = np.zeros((1, j * 8)), np.zeros(1), np.zeros(1)
    elif rule == "hoeffding":
        radius = hoeff
    return MechanismProgram(lhs, target, radius, j, 8, 1 / (8 * gamma), min(1, gamma / 8))


def envelope(q, g):
    return np.stack([q / (q + g * g * (1 - q)), g * g * q / (g * g * q + 1 - q)], -1)


def ratio_box(ad, g):
    a, d = ad[..., 0, :], ad[..., 1, :]
    probability = a / np.maximum(d, 1.0e-20)
    results = []
    for sign in [-1, 1]:
        order = np.argsort(sign * -probability, axis=-1)

        def prefix(value):
            cum = np.cumsum(np.take_along_axis(value, order, axis=-1), axis=-1)
            return value.sum(-1, keepdims=True) + (g * g - 1) * np.concatenate(
                [np.zeros_like(cum[..., :1]), cum], axis=-1
            )

        values = prefix(a) / prefix(d)
        results.append((np.min if sign < 0 else np.max)(values, axis=-1))
    return np.stack(results, axis=-1)


def endpoints(lp, ad):
    v = np.zeros((2, lp.cells, 8))
    v[:, :, QINDEX] = ad
    pairs = [lp.fractional_bound(*v, maximize=flag) for flag in (False, True)]
    return np.array([p[1] for p in pairs]), np.stack([p[0] for p in pairs])


def bound_row(ref, band, g, rule="bootstrap", witness=False):
    lp = mechanism_lp(ref[0], band, g, rule)
    try:
        vals, pi = endpoints(lp, ref[1])
    except RuntimeError as error:
        if (
            not str(error).startswith("Mechanism program failed:")
            or "infeasible" not in str(error).lower()
        ):
            raise
        return dict(status="infeasible", gamma=g, rule=rule)
    out = dict(status="ok", bounds=vals, width=vals[1] - vals[0], rule=rule, gamma=g)
    if witness:
        out.update(witness=pi)
    return out


def self_check():
    for g in GAMMA:
        for a in [np.array([[0, 0.3], [0.7, 0.3]]), np.array([[0.08, 0.22], [0.7, 0.3]])]:
            matrix = np.zeros((8, 7, 2))
            band = (np.zeros(56),) * 3
            lp = mechanism_lp(matrix, band, g, "box")
            b, _ = endpoints(lp, a)
            check(np.max(abs(b - ratio_box(a, g))) < 1e-7, "Threshold test failed.")
            if a[0, 0] == 0:
                check(np.max(abs(b - envelope(0.3, g))) < 1e-7, "Odds envelope test failed.")
    print("The threshold and odds-envelope checks passed for all seven sensitivity values.")


def point_counts(z, spec):
    labels = qcell(z, spec)
    events = event(z, spec)
    return np.stack([counts_for(l, h, 16) for l, h in zip(labels, events)])


def point_intervals(ref, band, ad, g):
    lp = mechanism_lp(ref[0], band, g, "bootstrap")
    seen = {}
    out = []
    for i, a in enumerate(ad):
        k = a.tobytes()
        if k not in seen:
            seen[k] = endpoints(lp, a)[0]
        out.append(seen[k])
        if (i + 1) % 128 == 0:
            print(f"Pointwise linear programs | Gamma {g} | {i + 1}/{len(ad)}")
    return np.stack(out)


def width_summary(arr):
    w = arr[:, 1] - arr[:, 0]
    return dict(mean=w.mean(), quantiles=np.quantile(w, [0.05, 0.25, 0.5, 0.75, 0.95]), bounds=arr)


def query_bank(d, s, choice, x, spec):
    path = ROOT / "private" / "bank" / d / str(s)
    mode = choice["proposal"]
    net = authorize_model(d, s, source_for(mode))
    if d in MEASURED:
        w = choice["table"][mode]["datasets"][d]["weight"]
    else:
        w = (
            read(ROOT / "weights" / d / str(s) / mode / "chosen.json")["w"]
            if mode.endswith("guidance")
            else 1
        )
    mask = library(d)[QINDEX]
    primary = []
    secondary = []
    for i in range(0, len(x), 8):
        name = path / f"{i}.npz"
        if not name.is_file():
            xx = x[i : i + 8]
            m = np.broadcast_to(mask, xx.shape).copy()
            z = predict(net, xx, m, 256, seedof("query-bank", d, s, i), mode, w)
            q = qstats(z, d)
            raw = dict(primary=q, cells=qcell(q, spec), events=event(q, spec), draws=z)
            if d == "ptbxl":
                secondary_spec = locked()["query"]["secondary"]["spec"]
                amp = qstats(z, d, "secondary")
                raw.update(
                    secondary=amp,
                    cells_secondary=qcell(amp, secondary_spec),
                    events_secondary=event(amp, secondary_spec),
                )
            npfile(name, **raw)
        with np.load(name) as a:
            primary.append(a["primary"])
            if d == "ptbxl":
                secondary.append(a["secondary"])
        if (i + 8) % 32 == 0:
            print(f"{d} | proposal bank {i + 8}/{len(x)}")
    return np.concatenate(primary), np.concatenate(secondary) if secondary else None


def accepted_check(q, spec, witness, g, key):
    lab = qcell(q, spec)
    hit = event(q, spec)
    rng = np.random.default_rng(seedof("acceptance", key, g))
    out = []
    for pi in [witness[0], np.mean(witness, axis=0), witness[1]]:
        w = pi[lab, QINDEX]
        exact = w.mean(1) / pi[:, QINDEX].max()
        check(exact.min() + 1e-6 >= 1 / g**2, "Acceptance floor violated.")
        keep = rng.random(w.shape) < w / pi[:, QINDEX].max()
        valid = keep.any(1)
        weighted = (w * hit).sum(1) / w.sum(1)
        delta = (keep[valid] * hit[valid]).sum(1) / keep[valid].sum(1) - weighted[valid]
        err = delta.std(ddof=1) / np.sqrt(len(delta)) if len(delta) > 1 else None
        out.append(
            dict(
                accepted=keep.mean(),
                expected=exact.mean(),
                floor=1 / g**2,
                usable=valid.sum(),
                mean_delta=delta.mean(),
                se=err,
                within_se=abs(delta.mean()) <= err if err is not None else None,
                ess=(w.sum(1) ** 2 / (w * w).sum(1)).mean(),
            )
        )
    return out


def decomposition(refs, proposals, band, folder):
    for key, ref in refs.items():
        for g in GAMMA:
            path = folder / f"{key}_g{g}.json"
            if path.exists():
                continue
            entry = dict(
                reference=key,
                box=bound_row(ref, band, g, "box"),
                hoeffding=bound_row(ref, band, g, "hoeffding"),
                moments=bound_row(ref, band, g, witness=True),
                envelope=envelope(ref[1][0].sum(), g),
            )
            for method, ad in proposals.items():
                line = dict(
                    box=width_summary(ratio_box(ad, g)),
                    envelope=width_summary(envelope(ad[:, 0].sum(-1), g)),
                )
                if entry["moments"]["status"] == "ok":
                    b = point_intervals(ref, band, ad, g)
                    line["moments"] = width_summary(b)
                entry[method] = line
            save(path, entry)
            print(key, g, entry["moments"]["status"])


def exact_gaussian(spec, x):
    # Project the exact conditional Gaussian onto the two hidden means before drawing.
    mask = library("gaussian")[QINDEX]
    o = oracle("gaussian", 17)
    obs, h, _, gain, L, _ = o.conditional_parts(mask)
    channel = h // 64
    proj = np.stack([(channel == i) / (channel == i).sum() for i in (0, 1)])
    factor = proj @ L
    T = np.linalg.cholesky(factor @ factor.T)
    mu = x.reshape(len(x), -1)[:, obs] @ gain.T @ proj.T
    rng = np.random.default_rng(183)
    out = []
    for row in mu:
        q = row + rng.standard_normal((100000, 2)) @ T.T
        out.append(counts_for(qcell(q, spec), event(q, spec), 16))
    return np.stack(out)


def oracle_study():
    q = locked()
    self_check()
    spec = q["gaussian"]
    root = ROOT / "sensitivity/gaussian"
    ref_file = root / "million.npz"
    if not ref_file.exists():
        sums = np.zeros((8, 7, 16))
        pairs = np.zeros((2, 16))
        ptrue = {k: np.zeros(2) for k in ("cell30", "cell60", "independent", "smooth", "visible")}
        for i in range(100):
            a = population("gaussian", 10000, f"million-{i}")
            matrix, both = measure(a, spec)
            sums += matrix
            pairs += both
            truth = event(qstats(a, "gaussian"), spec)
            for key in ptrue:
                mass = mechanism(a, spec, key)[:, QINDEX]
                ptrue[key] += np.array([truth @ mass, mass.sum()])
            if i % 10 == 9:
                print("Exact reference", 10000 * (i + 1), "/ 1000000")
        npfile(ref_file, matrix=sums / 100, ad=pairs / 100, **ptrue)
    with np.load(ref_file) as a:
        ref = (a["matrix"], a["ad"])
        ptrue = {k: a[k][0] / a[k][1] for k in a.files[2:]}
    x = population("gaussian", 200, "oracle-evaluation")
    path = root / "projected.npz"
    if not path.exists():
        npfile(path, ad=exact_gaussian(spec, x))
    with np.load(path) as a:
        exact = a["ad"]
    bank, _ = query_bank("gaussian", 17, q["selection"], x, spec)
    net = authorize_model("gaussian", 17, source_for(q["selection"]["proposal"]))
    generated = prior_draws(net, "gaussian", 4096, 1908)
    for kind in ptrue:
        dep = population("gaussian", 2000, "decomposition")
        b, grp, _, _ = deploy(dep, np.arange(len(dep)), spec, kind, 1888)
        decomposition(
            dict(exact=ref, model=measure(generated, spec)),
            dict(exact_conditional=exact, model_conditional=point_counts(bank, spec)),
            bands(b, grp, 714),
            root / kind,
        )
    save(root / "truth.json", ptrue)


def coverage_study(which):
    done("23A")
    self_check()
    spec = locked()["gaussian"]
    root = ROOT / "sensitivity/gaussian"
    with np.load(root / "million.npz") as a:
        ref = (a["matrix"], a["ad"])
    truth = read(root / "truth.json")
    for n in [500, 2000]:
        for kind in which:
            gt = {"cell30": 1 / 0.7, "cell60": 2.5, "independent": 1, "smooth": 2.5, "visible": 2.5}[
                kind
            ]
            rows = []
            path = root / "coverage" / kind / f"n{n}"
            for i in range(200):

                def draw():
                    seed = seedof("coverage", n, i, kind)
                    x = population("gaussian", n, "coverage-" + str(seed))
                    b, g, _, _ = deploy(x, np.arange(n), spec, kind, seed)
                    band = bands(b, g, seedof("bootstrap", seed))
                    return [
                        bound_row(ref, band, u)
                        for u in sorted(set([*GAMMA, gt] + ([gt / 2] if gt >= 2 else [])))
                    ]

                rows.append(cached(path / f"{i}.json", draw))
                if (i + 1) % 20 == 0:
                    print(f"{kind} n={n} coverage {i + 1}/200")
            summary = []
            for col in zip(*rows):
                vals = [v["bounds"] for v in col if v["status"] == "ok"]
                count = sum(a <= truth[kind] <= b for a, b in vals)
                summary.append(
                    dict(
                        gamma=col[0]["gamma"],
                        infeasible=200 - len(vals),
                        repetitions=200,
                        coverage=count / 200,
                        in_class=kind in ("cell30", "cell60", "independent"),
                        truth=truth[kind],
                        gamma_box=gt,
                        half_gamma_defined=gt >= 2,
                    )
                )
            save(path / "summary.json", summary)


def bank_job(s):
    q = locked()
    if not q["selection"]["ecg_extension"]:
        print("G1 blocked measured MNAR. No ECG test bank will be generated.")
        return
    folder = ROOT / "private" / "reference" / str(s)
    net = authorize_model("ptbxl", s, source_for(q["selection"]["proposal"]))
    for i in range(5):
        path = folder / f"prior{i}.npz"
        if not path.exists():
            z = prior_draws(net, "ptbxl", 8192, seedof("stability", s, i))
            npfile(path, x=z)
        print(f"PTB-XL s{s} | reference {i + 1}/5")
    if s == 17:
        x = heldout("ptbxl")[0]
        bank = query_bank("ptbxl", s, q["selection"], x, q["query"]["primary"]["spec"])
        npfile(ROOT / "private" / "query_values.npz", primary=bank[0], secondary=bank[1])


def model_reference(s, i):
    with np.load(ROOT / "private/reference" / str(s) / f"prior{i}.npz") as a:
        return a["x"]


def deploy_band(key):
    with np.load(ROOT / "private/ptbxl" / f"{key}_deployment.npz") as a:
        return bands(a["features"], a["groups"], 6386)


def ecg_bounds(key):
    q = locked()
    if not q["selection"]["ecg_extension"]:
        return
    done("23B")
    self_check()
    spec = q["query"][key]["spec"]
    base = ROOT / "sensitivity/ptbxl" / key
    train = data("ptbxl")["train"]
    refs = dict(real=measure(train, spec), model=measure(model_reference(17, 0)[:4096], spec))
    band = deploy_band(key)
    with np.load(ROOT / "private/query_values.npz") as f:
        bank = f[key]
    ad = point_counts(bank, spec)
    decomposition(refs, dict(proposal=ad), band, base)
    results = []
    for label, ref in refs.items():
        found = None
        for g in GAMMA:
            row = read(base / f"{label}_g{g}.json")
            entry = row["moments"]
            if entry["status"] != "ok":
                continue
            if entry["bounds"][0] <= 0.5 <= entry["bounds"][1] and found is None:
                found = g
            pi = np.array(entry["witness"])
            row["acceptance"] = accepted_check(bank, spec, pi, g, key)
            row["proposal_eligible"] = bool(q["selection"]["eligible"])
            row["interpret_population"] = label == "real" or (
                bool(q["selection"]["eligible"]) and q["query"][key]["interpretable"]
            )
            save(base / f"{label}_g{g}.json", row)
            if g == 2 and label == "real":
                effects = []
                rng = np.random.default_rng(3562)
                examples = []
                for i in range(0, len(bank), 8):
                    with np.load(ROOT / "private/bank/ptbxl/17" / f"{i}.npz") as a:
                        zz = a["draws"][:, :, :, library("ptbxl")[QINDEX, 0] == 0]
                    for k, z in enumerate(zz):
                        lab = qcell(bank[i + k], spec)
                        draws = []
                        for witness in pi:
                            w = witness[lab, QINDEX]
                            accepted = []
                            while len(accepted) < 128:
                                ix = rng.integers(len(z), size=512)
                                accepted.extend(
                                    ix[rng.random(len(ix)) < w[ix] / witness[:, QINDEX].max()].tolist()
                                )
                            draws.append(z[accepted[:128]])
                        lo, hi = draws
                        if i + k < 4:
                            examples.append([lo[:5], hi[:5]])
                        a = z.reshape(len(z), -1)
                        effects.append(
                            [energy(lo.reshape(128, -1), hi.reshape(128, -1)), energy(a[:128], a[128:])]
                        )
                npfile(ROOT / "private" / f"{key}_waveforms.npz", draws=examples)
                save(
                    base / "energy.json",
                    dict(
                        endpoint_and_base=effects,
                        comparison="128 rejection resamples from the empirical bank per endpoint and two disjoint sets of 128 base draws",
                    ),
                )
        results.append(dict(reference=label, tipping_point=found))
    save(base / "tipping.json", results)
    full, g, _ = heldout("ptbxl", True)
    rows = []
    for kind in ["cell60", "amplitude", "independent"]:
        b, grp, truth, _ = deploy(full, g, spec, kind, seedof("simulation", kind))
        testband = bands(b, grp, 2517)
        for gamma in GAMMA:
            line = bound_row(refs["real"], testband, gamma)
            rows.append(
                dict(
                    **line,
                    mechanism=kind,
                    truth=truth,
                    contains=line["bounds"][0] <= truth <= line["bounds"][1]
                    if line["status"] == "ok"
                    else None,
                )
            )
    save(base / "simulations.json", rows)
    save(
        base / "first_containment.json",
        {
            kind: next((r["gamma"] for r in rows if r["mechanism"] == kind and r["contains"]), None)
            for kind in ["cell60", "amplitude", "independent"]
        },
    )


def stability(s):
    q = locked()
    if not q["selection"]["ecg_extension"]:
        return
    done({17: "23B", 29: "23C", 43: "23D"}[s])
    train = data("ptbxl")["train"]
    for key in ("primary", "secondary"):
        spec = q["query"][key]["spec"]
        root = ROOT / "sensitivity/ptbxl" / key / "stability" / str(s)
        band = deploy_band(key)

        def assess(ref):
            a = bound_row(ref, band, 2)
            box = ratio_box(ref[1], 2)
            env = envelope(ref[1][0].sum(), 2)
            f = (box[1] - box[0]) / (env[1] - env[0]) if env[1] > env[0] else None
            return dict(moments=a, box=box, envelope=env, envelope_fraction=f)

        for r in range(5):
            p = root / f"draw{r}.json"
            if p.is_file():
                continue
            prior = model_reference(s, r)
            lines = []
            for n in (1024, 2048, 4096, 8192):
                for part in ["query", "augmented"]:
                    lines.append(dict(n=n, partition=part, **assess(measure(prior[:n], spec, part))))
            for seed in SEEDS:
                proj = np.random.default_rng(seed).normal(size=(12000, 8)).astype(np.float32) / np.sqrt(
                    12000
                )
                tr = train.reshape(len(train), -1) @ proj
                projected = prior[:4096].reshape(4096, -1) @ proj
                for j in [8, 16, 32, 64]:
                    clf = KMeans(j, n_init=10, random_state=seed).fit(tr)
                    lab = clf.predict(projected)
                    result = assess(measure(prior[:4096], spec, "random", lambda x: lab, j))
                    lines.append(dict(n=4096, partition="random", cells=j, seed=seed, **result))
                    if s == 17 and r == 0:
                        real = assess(measure(train, spec, "random", lambda x: clf.labels_, j))
                        lines.append(
                            dict(n=len(train), partition="real_random", cells=j, seed=seed, **real)
                        )
            if s == 17 and r == 0:
                for part in ["query", "augmented"]:
                    lines.append(
                        dict(
                            n=len(train), partition="real_" + part, **assess(measure(train, spec, part))
                        )
                    )
            save(p, lines)
            print(f"{key} stability | s{s} | prior {r + 1}/5")


def write_rows(out, name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(native(v)) if isinstance(v, (list, dict, np.ndarray, tuple)) else v
                    for k, v in row.items()
                }
            )


def tint(v):
    v = np.asarray(v, dtype=float)
    se = stats.sem(v)
    margin = se * stats.t.ppf(0.975, len(v) - 1)
    return [v.mean() - margin, v.mean() + margin]


def holm(rows):
    ranked = sorted(rows, key=lambda v: v["p"])
    p = 0
    for i, r in enumerate(ranked):
        p = max(p, min(1, (len(rows) - i) * r["p"]))
        r["holm_p"] = p
        intervals = [*r["group_ci"], r["seed_ci"], *r["twenty_minute_ci"]]
        r["established"] = p < 0.05 and (
            all(a[1] < 0 for a in intervals) or all(a[0] > 0 for a in intervals)
        )


def l1(scores, metric):
    return np.asarray([a[metric] for a in scores["per_record"]])


def read_score(d, s, p, c, m):
    row = read(ROOT / "evaluation" / d / str(s) / p / c / (m + ".json"))
    check(
        row["tag"]
        == dict(
            dataset=d,
            seed=s,
            part=p,
            case=c,
            method=m,
            mask_hash=row["tag"]["mask_hash"],
            lock=file_hash(ROOT / "protocol/lock.json"),
        ),
        "Mismatched benchmark evidence.",
    )
    check(
        row["records"] == (256 if p == "grid" else 512)
        and row["draws"] == (39 if m in ["diffusion", "csdi", "exact", "vae"] else 1),
        "Missing cases or draws.",
    )
    return row


def aggregate_benchmark(out, q):
    data_rows = []
    main = []
    contrasts = []
    grid = []
    controls = []
    costs = []
    calibration = []
    realism = []
    strata = []
    bins = []
    for d in (*MEASURED, *CONTROL):
        print(f"Aggregating {d} from saved scores.")
        for part in ["grid", "core"] if d in MEASURED else ["controlled"]:
            seeds = [17] if part == "grid" else members(d)
            allgap = {}
            for c in CORE if part == "core" else design_cases(d):
                rows = {m: [read_score(d, s, part, c, m) for s in seeds] for m in methods(d, part)}
                first = rows["mean"][0]
                check(
                    all(
                        e["tag"]["mask_hash"] == first["tag"]["mask_hash"]
                        and e["group_indices"] == first["group_indices"]
                        for rr in rows.values()
                        for e in rr
                    ),
                    "Unpaired masks, groups or records.",
                )
                info = dict(
                    dataset=d,
                    part=part,
                    case=c,
                    records=first["records"],
                    groups=first["groups"],
                    seeds=len(seeds),
                    missing=first["missing_fraction"],
                )
                data_rows.append(info)
                for m, rr in rows.items():
                    common = dict(**info, method=m, draws=rr[0]["draws"])
                    for seed, row in zip(seeds, rr):
                        trained = m not in (*CLASSICAL, "exact")
                        model = source_for(row["mode"]) if m == "diffusion" else m
                        meta = read(modeldir(d, seed, model) / "done.json") if trained else {}
                        costs.append(
                            dict(
                                **common,
                                seed=seed,
                                updates=meta.get("updates"),
                                selected=meta.get("selected"),
                                sequences=meta.get("sequences"),
                                training_seconds=meta.get("train_seconds"),
                                stop=meta.get("stop"),
                                seconds_record=row["seconds_per_record"],
                                nfe=row["nfe"],
                            )
                        )
                        for region in ["all", "limb", "precordial"] if d == "ptbxl" else ["all"]:
                            item = row if region == "all" else row[region]
                            realism.append(dict(**common, area=region, seed=seed, **item["realism"]))
                            strata.append(
                                dict(
                                    **common,
                                    area=region,
                                    seed=seed,
                                    determined_n=item["gap"].get("determined_n"),
                                    determined_mse=item["gap"].get("determined_mse"),
                                    strata=item["by_stratum"],
                                )
                            )
                        if row["draws"] > 1:
                            calibration.append(
                                dict(
                                    **common,
                                    seed=seed,
                                    rank_histogram=row["rank_histogram"],
                                    spread_error=row["spread_error"],
                                    **{
                                        k: v
                                        for k, v in row["metrics"].items()
                                        if k.startswith(("coverage", "width"))
                                    },
                                )
                            )
                    if part == "grid" and m in ("diffusion", "interpolation", "ccr"):
                        for area in ["all", "limb", "precordial"] if d == "ptbxl" else ["all"]:
                            gap = rr[0]["gap"] if area == "all" else rr[0][area]["gap"]
                            bucket = allgap.setdefault((area, m), np.zeros((3, 256, 16)))
                            bucket += np.stack([gap[k] for k in ("squared", "positions", "spread")])
                    for area in ["all", "limb", "precordial"] if d == "ptbxl" else ["all"]:
                        records = rr if area == "all" else [r[area] for r in rr]
                        for metric in records[0]["metrics"]:
                            values = [r["metrics"][metric] for r in records]
                            line = dict(**common, area=area, metric=metric, estimate=np.mean(values))
                            if part == "grid":
                                z = l1(records[0], metric)
                                ci = contrast(z, np.zeros(len(z)), first["group_indices"], 2000, 529)[
                                    "group_bootstrap95"
                                ]
                                grid.append(dict(**line, low=ci[0], high=ci[1]))
                            elif part == "core":
                                lo, hi = tint(values)
                                main.append(dict(**line, low=lo, high=hi))
                            else:
                                ref = np.mean([r["metrics"][metric] for r in rows["exact"]])
                                controls.append(
                                    dict(
                                        **line,
                                        reference=ref,
                                        relative_gap=(line["estimate"] - ref) / ref if ref else None,
                                    )
                                )
                if part == "core":
                    for label, base in [
                        ("classical", q["classical"][d + "/" + c]["best"]),
                        ("regressor", "regressor"),
                        ("csdi", "csdi"),
                    ]:
                        per = []
                        ci = []
                        wide = []
                        for i, (left, right) in enumerate(zip(rows["diffusion"], rows[base])):
                            a, b = l1(left, "fair_crps"), l1(right, "fair_crps")
                            res = contrast(a, b, left["group_indices"], 2000, 927 + i)
                            per.append(res["difference"])
                            ci.append(res["group_bootstrap95"])
                            if d == "gas":
                                wide.append(
                                    contrast(a, b, left["groups20"], 2000, 927 + i)["group_bootstrap95"]
                                )
                        p = stats.ttest_1samp(per, 0).pvalue if np.std(per) > 0 else float(per[0] == 0)
                        contrasts.append(
                            dict(
                                **info,
                                comparison=label,
                                baseline=base,
                                delta=np.mean(per),
                                group_ci=ci,
                                twenty_minute_ci=wide,
                                seed_ci=tint(per),
                                p=p,
                            )
                        )
            if part == "grid":
                for area, m in allgap:
                    if m != "diffusion":
                        continue
                    err, n, spread = allgap[area, m]
                    _, idx = np.unique(first["group_indices"], return_inverse=True)
                    size = idx.max() + 1
                    w = np.random.default_rng(742).multinomial(size, np.full(size, 1 / size), 2000)[
                        :, idx
                    ]
                    for ref in ["interpolation", "ccr"]:
                        b = allgap[area, ref][0]
                        for code in range(16):
                            if n[:, code].sum() == 0 or not b[:, code].sum():
                                continue
                            den = w @ b[:, code]
                            num = w @ err[:, code]
                            valid = den > 0
                            low, high = np.quantile(num[valid] / den[valid], [0.025, 0.975])
                            bins.append(
                                dict(
                                    dataset=d,
                                    area=area,
                                    reference=ref,
                                    visible=bool(code % 2),
                                    gap_ms=10 * 2 ** (code // 2),
                                    positions=n[:, code].sum(),
                                    ratio=err[:, code].sum() / b[:, code].sum(),
                                    low=low,
                                    high=high,
                                    spread=spread[:, code].sum() / n[:, code].sum(),
                                    valid_bootstraps=valid.sum(),
                                )
                            )
        if d in MEASURED:
            for method in ["classical", "regressor", "csdi"]:
                holm([r for r in contrasts if r["dataset"] == d and r["comparison"] == method])
    write_rows(out, "T1_cases", data_rows)
    write_rows(out, "T2_core", main)
    write_rows(out, "T3_paired_CRPS", contrasts)
    write_rows(out, "T6_cost", costs)
    write_rows(out, "T8_grid", grid)
    write_rows(out, "controlled", controls)
    write_rows(out, "gap_bins", bins)
    write_rows(out, "calibration", calibration)
    write_rows(out, "realism", realism)
    write_rows(out, "strata", strata)
    return grid, controls, bins, calibration


def saved_diagnostics(out, q):
    fid = []
    selection = []
    for d in CONTROL:
        for seed in members(d):
            for mode in SAMPLERS if d == "gaussian" else ["direct"]:
                for c in FID:
                    a = read(ROOT / "fidelity" / d / str(seed) / mode / (c + ".json"))
                    fid.append(
                        dict(
                            dataset=d,
                            seed=seed,
                            method=mode,
                            case=c,
                            draws=a["draws"],
                            n=len(a["records"]),
                            passed=a.get("passed"),
                            **a["median"],
                            floor=a["noise_floor"],
                            excess=a.get("excess"),
                            rank_index=a.get("rank_index"),
                            p99=a.get("exact_p99"),
                        )
                    )
    write_rows(out, "T4_fidelity", fid)
    choice = q["selection"]
    for mode, v in choice["table"].items():
        for d, value in v["datasets"].items():
            for c in CASES:
                row = read(ROOT / "selection" / d / mode / (c + "50.json"))
                a = row["coherence"]
                selection.append(
                    dict(
                        method=mode,
                        dataset=d,
                        case=c,
                        eligible=v["eligible"],
                        rank=v["rank_points"],
                        nfe=v["nfe"],
                        benchmark=choice["benchmark"] == mode,
                        proposal=choice["proposal"] == mode,
                        weight=value["weight"],
                        crps=np.mean(row["crps"]),
                        auc=a["auc"],
                        control=row["negative_control"],
                        accuracy_auc=row["accuracy"]["auc"],
                        max_abs_smd=max(abs(np.array(a["smd"]))),
                        variance_min=min(a["variance_ratio"]),
                        variance_max=max(a["variance_ratio"]),
                    )
                )
    write_rows(out, "T5_selection", selection)
    query = []
    if choice["ecg_extension"]:
        for key, meta in q["query"].items():
            root = ROOT / "sensitivity/ptbxl" / key / "stability"
            for s in SEEDS[:3]:
                samples = [read(root / str(s) / f"draw{i}.json") for i in range(5)]
                est = [
                    r["moments"]["bounds"]
                    for sample in samples
                    for r in sample
                    if r["partition"] == "query" and r["n"] == 4096 and r["moments"]["status"] == "ok"
                ]
                sd = np.std(est, axis=0, ddof=1) if len(est) == 5 else None
                spans = []
                for sample in samples:
                    for seed in SEEDS:
                        v = [
                            r["moments"]
                            for r in sample
                            if r["partition"] == "random"
                            and r["seed"] == seed
                            and r["moments"]["status"] == "ok"
                        ]
                        if len(v) == 4:
                            ratio = np.max(np.ptp([t["bounds"] for t in v], axis=0)) / max(
                                1.0e-15, np.mean([t["width"] for t in v])
                            )
                            spans.append(ratio)
                stable = sd is not None and max(sd) <= 0.02 and len(spans) == 25 and max(spans) <= 0.25
                query.append(
                    dict(
                        query=key,
                        seed=s,
                        ks=meta["ks"],
                        frequency=meta["frequency"],
                        difference=meta["difference"],
                        interval=meta["interval"],
                        audit_passed=meta["interpretable"],
                        endpoint_sd=sd,
                        cell_span_ratio=max(spans) if spans else None,
                        complete_cell_checks=len(spans),
                        stable=stable,
                        scope="Configuration only" if not stable else "Stability checks passed",
                        model_interpretation="Not interpretable"
                        if s != 17 or not meta["interpretable"] or not choice["eligible"]
                        else "Conditional on the specified class",
                    )
                )
    else:
        query.append(dict(status="Measured MNAR excluded at G1 or by team decision."))
    write_rows(out, "T7_query", query)
    return fid, selection


def rate_report():
    q = locked()
    done("21")
    expected = []
    scores = []
    pending = []
    for lane, d in [("22D", "ptbxl"), ("22E", "gas")]:
        path = ROOT / "masks" / f"{d}.npz"
        check(file_hash(path) == q["subsets"][d]["archive"], "Changed masks.")
        with np.load(path) as a:
            for c in design_cases(d):
                m = a[c][:256].astype(np.float32)
                tag = dict(
                    dataset=d,
                    pattern=c[:-2],
                    nominal_percent=int(c[-2:]),
                    realized_percent=float((m == 0).mean() * 100),
                    case=c,
                    seed=17,
                    owner=lane,
                )
                rows = []
                missing = []
                for method in methods(d, "grid"):
                    if not (ROOT / "evaluation" / d / "17/grid" / c / (method + ".json")).is_file():
                        missing.append(method)
                        continue
                    v = read_score(d, 17, "grid", c, method)
                    check(
                        v["tag"]["mask_hash"] == digest(m)
                        and abs(v["missing_fraction"] - tag["realized_percent"] / 100) < 1e-7,
                        "Unexpected grid mask.",
                    )
                    check(v["hidden"] == int((m == 0).sum()), "Hidden-position count mismatch.")
                    for key in ["mse", "fair_mse", "mae", "fair_crps", "fair_energy"]:
                        check(math.isfinite(v["metrics"][key]), "Invalid grid metric.")
                    if method == "diffusion":
                        check(
                            v["mode"] == q["selection"]["benchmark"] and v["draws"] == 39,
                            "Unexpected benchmark sampler.",
                        )
                        check(sum(v["rank_histogram"]) == v["hidden"], "Incorrect rank histogram total.")
                    rows.append(v)
                    scores.append(
                        dict(
                            **tag,
                            method=method,
                            records=v["records"],
                            groups=v["groups"],
                            draws=v["draws"],
                            hidden=v["hidden"],
                            **v["metrics"],
                            amplitude_w1=v["realism"]["amplitude"]["w1"],
                            difference_w1=v["realism"]["difference"]["w1"],
                            peak_to_peak_w1=v["realism"]["peak_to_peak"]["w1"],
                        )
                    )
                if rows:
                    check(
                        all(r["group_indices"] == rows[0]["group_indices"] for r in rows),
                        "Unpaired evaluation groups.",
                    )
                if missing:
                    pending.append((d, c, lane, missing))
                expected.append(dict(**tag, completed=len(rows), missing=missing))
    check(
        len(expected) == 30 and len(set((a["dataset"], a["case"]) for a in expected)) == 30,
        "Incorrect measured design.",
    )
    target = ROOT / "rate_audits" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target.mkdir(parents=True, exist_ok=False)
    write_rows(target, "coverage", expected)
    write_rows(target, "measured_scores", scores)
    for d in MEASURED:
        for pattern in CASES:
            rates = [r for r in expected if r["dataset"] == d and r["pattern"] == pattern]
            print(
                f"{d} / {pattern} | "
                + " | ".join(f"{a['nominal_percent']}% {a['completed']}/8" for a in rates)
            )
    print(f"Complete measured cases: {30 - len(pending)}/30. Scores: {len(scores)}/240.")
    print("Rate audit directory:", target)
    if pending:
        print("Pending notebooks:", ", ".join(sorted({r[2] for r in pending})))
        return False
    print("All five rates and all three patterns are present for both measured datasets at seed 17.")
    print(
        "This audit verifies the rate grid. It does not establish calibration, generalization across seeds or superiority."
    )
    return True


def draw_report(out, q, grid, controls, bins, cal, fidelity, selection):
    import matplotlib.pyplot as plt

    def savefig(fig, name):
        fig.tight_layout()
        fig.savefig(out / (name + ".png"), dpi=160, bbox_inches="tight")
        plt.close(fig)

    for metric in ("fair_crps", "mse", "fair_energy"):
        fig, ax = plt.subplots(2, 3, figsize=(14, 7))
        for i, d in enumerate(MEASURED):
            for j, p in enumerate(CASES):
                a = ax[i, j]
                for m in methods(d, "grid"):
                    v = [
                        r
                        for r in grid
                        if r["dataset"] == d
                        and r["area"] == "all"
                        and r["metric"] == metric
                        and r["method"] == m
                        and r["case"][:-2] == p
                    ]
                    t = [int(r["case"][-2:]) for r in v]
                    a.plot(t, [r["estimate"] for r in v], ".-", label=m)
                    a.fill_between(t, [r["low"] for r in v], [r["high"] for r in v], alpha=0.10)
                a.set(title=f"{d} / {p}", xlabel="Missing (%)", ylabel=metric, yscale="log")
        ax[0, 2].legend(loc="upper left", bbox_to_anchor=(1, 1))
        savefig(fig, "F1_" + metric)
    for metric in ("fair_crps", "mae", "fair_energy"):
        fig, ax = plt.subplots(1, 3, figsize=(16, 5))
        for a, d in zip(ax, CONTROL):
            ms = methods(d, "controlled")
            cases = design_cases(d)
            table = {
                (r["method"], r["case"]): r["relative_gap"]
                for r in controls
                if r["dataset"] == d and r["metric"] == metric
            }
            z = np.array([[table[m, c] for c in cases] for m in ms], float)
            img = a.imshow(z, aspect="auto", cmap="viridis")
            a.set_xticks(range(len(cases)), cases, rotation=80)
            a.set_yticks(range(len(ms)), ms)
            a.set_title(d + " / " + metric)
            fig.colorbar(img, ax=a)
        savefig(fig, "F2_" + metric)
    fig, ax = plt.subplots(2, 4, figsize=(17, 7))
    for j, (d, area) in enumerate(
        [("ptbxl", "all"), ("ptbxl", "limb"), ("ptbxl", "precordial"), ("gas", "all")]
    ):
        for i, vis in enumerate([False, True]):
            a = ax[i, j]
            for m in ["interpolation", "ccr"]:
                v = [
                    r
                    for r in bins
                    if r["dataset"] == d
                    and r["area"] == area
                    and r["visible"] == vis
                    and r["reference"] == m
                ]
                if not v:
                    continue
                t = [r["gap_ms"] for r in v]
                ln = a.plot(t, [r["ratio"] for r in v], "o-", label=m)[0]
                a.fill_between(t, [r["low"] for r in v], [r["high"] for r in v], alpha=0.15)
                first = next((r for r in v if r["high"] < 1), None)
                if first:
                    a.axvline(first["gap_ms"], ls=":", color=ln.get_color())
            if a.lines:
                a.legend()
            a.axhline(1, color="gray", ls="--")
            a.set(
                xlabel="Gap bin, lower edge (ms)",
                ylabel="MSE ratio",
                title=f"{d} / {area} / visible {vis}",
                xscale="log",
                yscale="log",
            )
    savefig(fig, "F3_crossover")
    for d in MEASURED:
        fig, ax = plt.subplots(3, 5, figsize=(17, 9))
        for j, c in enumerate(CORE):
            for m in ("vae", "diffusion", "csdi"):
                v = [
                    r
                    for r in cal
                    if r["part"] == "core" and r["dataset"] == d and r["method"] == m and r["case"] == c
                ]
                hist = np.sum([r["rank_histogram"] for r in v], axis=0)
                ax[0, j].plot(hist / hist.sum(), label=m)
                ax[0, j].set_title(c)
                ax[1, j].plot(
                    [0.5, 0.8, 0.9],
                    [np.mean([r["coverage" + l] for r in v]) for l in ("50", "80", "90")],
                    "o-",
                )
                pt = np.mean([[[b["mean_sd"], b["rmse"]] for b in r["spread_error"]] for r in v], axis=0)
                ax[2, j].plot(*pt.T, "o-")
            ax[0, j].axhline(1 / 40, ls=":", color="gray")
            ax[1, j].plot([0.5, 0.9], [0.5, 0.9], ls=":", color="gray")
            ax[1, j].set_xlabel("Nominal coverage")
            ax[2, j].set_xlabel("Predicted spread")
        ax[0, 0].legend()
        for i, name in enumerate(("Rank frequency", "Coverage", "RMSE")):
            ax[i, 0].set_ylabel(name)
        savefig(fig, "F4_" + d)
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    for a, title in zip(
        ax.flat, ["Variance ratio", "Sliced W2 squared excess", "Coherence AUC", "Maximum absolute SMD"]
    ):
        for j, mode in enumerate(SAMPLERS):
            if title in ("Variance ratio", "Sliced W2 squared excess"):
                vals = [
                    r["variance"] if title == "Variance ratio" else r["excess"]["sliced_w2_sq"]
                    for r in fidelity
                    if r["dataset"] == "gaussian" and r["method"] == mode
                ]
            else:
                vals = [
                    r["auc" if title == "Coherence AUC" else "max_abs_smd"]
                    for r in selection
                    if r["method"] == mode
                ]
            a.scatter(vals, [j] * len(vals), s=14)
        a.set_yticks(range(7), SAMPLERS)
        a.set_title(title)
    savefig(fig, "F5_samplers")
    for d in MEASURED:
        fig, axes = plt.subplots(3, 3, figsize=(15, 8))
        for i, c in enumerate(("entry50", "block50", "blackout50")):
            for j, m in enumerate(("interpolation", "diffusion", "csdi")):
                a = axes[i, j]
                with np.load(ROOT / "evaluation" / d / "17/core" / c / (m + "_examples.npz")) as f:
                    truth = f["truth"][0, 1]
                    vis = f["visible"][0, 1]
                    z = f["draws"][0, :, 1]
                    a.plot(z[:8].T, alpha=0.4, lw=1, color="#127C80")
                    a.plot(truth, color="black", lw=0.8)
                    a.scatter(np.flatnonzero(vis), truth[vis.astype(bool)], s=1, color="#CF6723")
                    a.set_title(f"{d} / {c} / {m}")
        savefig(fig, "F6_" + d)
    if q["selection"]["ecg_extension"]:
        for key in ("primary", "secondary"):
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            base = ROOT / "sensitivity/ptbxl" / key
            for a, ref in zip(ax, ["real", "model"]):
                rows = [read(base / f"{ref}_g{g}.json") for g in GAMMA]
                for k, color in zip(("box", "envelope", "moments"), ("gray", "orange", "teal")):
                    v = np.array(
                        [r[k] if k == "envelope" else r[k].get("bounds", [np.nan, np.nan]) for r in rows]
                    )
                    a.plot(GAMMA, v[:, 0], color=color, label=k)
                    a.plot(GAMMA, v[:, 1], color=color)
                a.axhline(0.5, ls=":", color="black")
                warning = ref == "model" and (
                    not q["query"][key]["interpretable"] or not q["selection"]["eligible"]
                )
                a.set(
                    xlabel="Gamma",
                    ylabel="Population probability",
                    title=ref + (" / not interpretable" if warning else " / specified class"),
                )
                a.legend()
            savefig(fig, "F7_" + key)
            fig, ax = plt.subplots(1, 2, figsize=(9, 4))
            vals = q["query"][key]["qq"]
            for j, a in enumerate(ax):
                for ref in ("train", "prior", "conditional"):
                    a.plot(np.array(vals["validation"])[:, j], np.array(vals[ref])[:, j], label=ref)
                a.legend()
                a.set(xlabel="Validation quantile", ylabel="Reference quantile")
            savefig(fig, "F7_qq_" + key)
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
            for s in SEEDS[:3]:
                files = [read(base / "stability" / str(s) / f"draw{i}.json") for i in range(5)]
                for i, (partition, field) in enumerate([("query", "n"), ("random", "cells")]):
                    vals = [
                        r
                        for rows in files
                        for r in rows
                        if r["partition"] == partition and r["moments"]["status"] == "ok"
                    ]
                    ax[i].scatter(
                        [r[field] for r in vals],
                        [r["moments"]["width"] for r in vals],
                        alpha=0.5,
                        s=10,
                        label=f"s{s}",
                    )
                    ax[i].set(
                        xlabel=field,
                        ylabel="Population width at Gamma 2",
                        title=partition + " / feasible cases",
                    )
            ax[0].legend()
            savefig(fig, "F8_stability_" + key)
            samples = ROOT / "private" / f"{key}_waveforms.npz"
            if samples.is_file():
                with np.load(samples) as f:
                    draws = f["draws"]
                fig, ax = plt.subplots(2, 2, figsize=(10, 6))
                for i, a in enumerate(ax.flat):
                    for j, color in enumerate(["teal", "darkorange"]):
                        a.plot(draws[i, j, :, 10].T, color=color, lw=0.6, alpha=0.6)
                    a.set_title(f"Window {i + 1}, lead V5")
                fig.suptitle("Endpoint mechanisms at Gamma 2, teal lower and orange upper")
                savefig(fig, "F7_endpoints_" + key)
    root = ROOT / "sensitivity/gaussian"
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for kind in ["cell30", "cell60", "independent", "visible", "smooth"]:
        for i, n in enumerate((500, 2000)):
            r = read(root / "coverage" / kind / f"n{n}/summary.json")
            ax[i].plot([t["gamma"] for t in r], [t["coverage"] for t in r], ".-", label=kind)
            ax[i].set(title=f"Gaussian n={n}", xlabel="Gamma", ylabel="Coverage")
            ax[i].axhline(0.95, ls=":", color="gray")
    ax[0].legend()
    for ref in ["exact", "model"]:
        rows = [read(root / "cell60" / f"{ref}_g{g}.json") for g in GAMMA]
        for mode in ("exact_conditional", "model_conditional"):
            ax[2].plot(
                GAMMA,
                [r[mode].get("moments", {}).get("mean", np.nan) for r in rows],
                ".-",
                label=ref + " / " + mode,
            )
    ax[2].legend(fontsize=7)
    ax[2].set(xlabel="Gamma", ylabel="Mean pointwise width", title="Cell mechanism, strength 0.6")
    savefig(fig, "F8_gaussian")


def publish():
    q = locked()
    expected = wave("22") + wave("23", "ABCD") + wave("24") + wave("25", "ABC")
    missing = [a for a in expected if not (ROOT / "status" / (a + ".json")).is_file()]
    if not q["selection"]["ecg_extension"]:
        missing = [
            a for a in missing if a not in ("23B", "23C", "23D", "24A", "24B", "25A", "25B", "25C")
        ]
        expected = [
            a for a in expected if a not in ("23B", "23C", "23D", "24A", "24B", "25A", "25B", "25C")
        ]
    if missing:
        print("Waiting for notebooks " + ", ".join(missing))
        print("No partial package has been labelled complete.")
        return
    for a in expected:
        done(a)
    out = ROOT / "exports" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    write_rows(
        out,
        "T1_cohorts",
        [
            dict(
                dataset=d,
                counts=read(archive(d) / "cohort.json")["counts"],
                exclusions=read(archive(d) / "cohort.json").get("exclusions"),
            )
            for d in MEASURED
        ],
    )
    check(rate_report(), "Missing rate rows. See the rate audit.")
    pieces = aggregate_benchmark(out, q)
    details = saved_diagnostics(out, q)
    draw_report(out, q, *pieces, *details)
    save(out / "selection.json", q["selection"])
    save(out / "G1.json", q["review"])
    save(out / "audit.json", q["query"])
    save(
        out / "receipt.json",
        dict(lock=file_hash(ROOT / "protocol/lock.json"), release=VERSION, generated=stamp()),
    )
    for csvfile in out.glob("T*.csv"):
        if csvfile.stem not in ("T3_paired_CRPS", "T2_core"):
            continue
        with csvfile.open() as h:
            rows = list(csv.DictReader(h))
        lines = [
            r"\begin{longtable}{lllr}",
            r"\hline",
            r"Dataset & Case & Method & Fair CRPS or difference \\",
            r"\hline",
        ]
        for row in rows:
            if row.get("metric", "fair_crps") != "fair_crps" or row.get("area", "all") != "all":
                continue
            fields = [row["dataset"], row["case"], row.get("method", row.get("baseline"))]
            lines.append(
                " & ".join(fields + [f"{float(row.get('estimate', row.get('delta'))):.7g}"]) + r" \\"
            )
        lines.extend([r"\hline", r"\end{longtable}"])
        (out / (csvfile.stem + ".tex")).write_text("\n".join(lines) + "\n")
    zip_path = out / "report.zip"
    with ZipFile(zip_path, "w", ZIP_DEFLATED) as bundle:
        for path in sorted(out.iterdir()):
            if path != zip_path:
                bundle.write(path, path.name)
        for f in ["PROTOCOL.md", "design.json"]:
            bundle.write(ROOT / "protocol" / f, "protocol/" + f)
        for folder in ["sensitivity", "selection", "fidelity"]:
            for p in (ROOT / folder).rglob("*.json"):
                if "coverage" in p.parts and p.name != "summary.json":
                    continue
                bundle.write(p, str(p.relative_to(ROOT)))
    with ZipFile(zip_path) as bundle:
        check(bundle.testzip() is None, "Report archive failed CRC verification.")
    print("Final report inputs:", zip_path)
    print(
        "Keep this bundle private. Example figures include measured signal traces. No LaTeX compiler was invoked."
    )


def consent():
    path = ROOT / "g1_choice.json"
    check(
        path.exists(), "Run 13_0 first. Review G1 and record the team decision before starting a lane."
    )
    decision = read(path)
    check(
        decision["review"] == identity(gates()) and decision["release"] == VERSION, "Stale G1 decision."
    )
    return decision


def first():
    ready_for_review = True
    for tag, d, sub in [("11", "gas", ""), ("12A", "ptbxl", "12A"), ("12B", "ptbxl", "12B")]:
        path = ecg.ROOT / d / sub / PINS[d]
        state = (
            read(path / "status.json")["status"] if (path / "status.json").exists() else "not visible"
        )
        ready_for_review &= state == "complete"
        print(f"{tag} | {d} | saved state: {state}")
        if state != "complete":
            print("Expected folder:", path)
            for name in ("R0_raw", "R0", "R1", "R2", "R3", "R4"):
                h = path / name / "history.json"
                if h.is_file():
                    history = read(h)
                    if history:
                        print(
                            f"  {name} | last saved update {history[-1]['step']} | validation fair CRPS {history[-1]['score']:.7g}"
                        )
    if not ready_for_review:
        print(
            "G1 is pending. A saved state does not verify process activity. Rerun this cell after all three results are visible. No training lane has been enabled."
        )
        return
    review()
    path = ROOT / "g1_choice.json"
    if path.exists():
        print("Existing G1 decision:", consent())
        return
    choice = os.environ.get("G1_DECISION", "Review only")
    if choice == "Review only":
        print(
            "The study is paused at G1. Review the results and select a continuation option before rerunning this cell."
        )
        return
    check(
        choice in ("Continue with WP6 where permitted", "Continue without measured MNAR"),
        "Unknown G1 decision.",
    )
    allow = choice == "Continue with WP6 where permitted" and gates()["ptbxl"]["verdict"] != "stop_mnar"
    fixed(path, dict(release=VERSION, review=identity(gates()), mnar=allow, decision=choice))
    print("Cleared for 13A-D and 14A-F. Measured MNAR enabled:", allow)


def done(action):
    p = ROOT / "status" / (action + ".json")
    check(p.is_file(), f"Notebook {action} is required. Wait for it to finish and for Drive to sync.")
    status = read(p)
    check(
        status["release"] == VERSION and status["action"] == action and status["state"] == "complete",
        "Check notebook " + action,
    )


def finish(action):
    fixed(ROOT / "status" / (action + ".json"), dict(action=action, release=VERSION, state="complete"))
    print(f"{action} complete | {ROOT}")


def wave(prefix, letters="ABCDEF"):
    return [prefix + letter for letter in letters]


REQUIRED = wave("13", "ABCD") + wave("14") + wave("15") + wave("16") + wave("17")
MODE_GROUPS = [
    ("repaint",),
    ("prior_repaint",),
    ("guidance",),
    ("prior_guidance",),
    ("direct", "replacement"),
    ("prior_replacement",),
]
CONTROL_JOBS = [
    ("gaussian", 17),
    ("gaussian", 29),
    ("gaussian", 43),
    ("mixture", 17),
    ("student_t", 17),
    ("mixture", 29),
    ("student_t", 29),
    ("mixture", 43),
    ("student_t", 43),
]


def measured_lane(i):
    return (
        [("ptbxl", SEEDS[i])] + ([("gas", SEEDS[i])] if i < 3 else [])
        if i < 5
        else [("gas", 53), ("gas", 67)]
    )


def parent(d, s):
    if d in CONTROL or d == "legacy":
        return next(a for a, v in STARTERS.items() if (d, s) in v)
    return next(a for i, a in enumerate(wave("14")) if (d, s) in measured_lane(i))


def smoke():
    from diffusion_imputation.experiments.generator_data import exact_check

    r = exact_check(CFG)
    check(
        r["passed"] if "passed" in r else all(r["checks"].values()), "Exact sampler verification failed."
    )
    self_check()
    rng = np.random.default_rng(173)
    u, v = rng.normal(size=(2, 5000, 12))
    val = auc(u, v)
    check(abs(val - 0.5) < 0.05, f"Independent AUC self-check failed: {val}")
    for mode in SAMPLERS:
        torch.manual_seed(321)
        model = get_model("gaussian", "diffusion", (4, 64), cfg("gaussian", 17, "diffusion")).to(DEVICE)
        y = population("gaussian", 2, "smoke")
        m = case_mask(y.shape, "block50", "smoke")
        z = predict(model, y, m, 2, 100, mode)
        z2 = predict(model, y + 3 * (1 - m), m, 2, 100, mode)
        check(np.allclose(z, z2, atol=1e-5), "Hidden information entered " + mode)
    print("Sampler checks passed on simulated inputs.")


def main(action):
    cpu = action in (
        "13_0",
        "20",
        "21",
        "22G",
        "24A",
        "24B",
        "24C",
        "24D",
        "24E",
        "24F",
        "25A",
        "25B",
        "25C",
        "26",
    )
    ready(not cpu)
    print(f"Notebook {action} | {ROOT}")
    if action == "13_0":
        first()
        return
    consent()
    if action == "20":
        done("19")
        sign()
        if (ROOT / "protocol/lock.json").is_file():
            finish(action)
        return
    if action == "22G":
        rate_report()
        return
    if action == "26":
        publish()
        return
    if (ROOT / "status" / (action + ".json")).exists():
        done(action)
        print("Completed lane found. No work repeated.")
        return
    i = ord(action[-1]) - 65 if action[-1].isalpha() else -1
    if action in STARTERS:
        start_lane(action)
    elif action in wave("14"):
        for d, s in measured_lane(i):
            train_job(d, s)
    elif action in wave("15"):
        smoke()
        for d, s in CONTROL_JOBS[i::6]:
            done(parent(d, s))
            wp2(d, s)
        if i == 3:
            done("13D")
            legacy()
    elif action in wave("16"):
        done("14A")
        for d in MEASURED:
            for mode in MODE_GROUPS[i]:
                wp3(d, mode)
    elif action in wave("17"):
        for d, s in measured_lane(i) + CONTROL_JOBS[i::6]:
            done(parent(d, s))
            fit(d, s, "csdi")
    elif action == "19":
        locker()
    elif action == "21":
        done("20")
        stage_test()
    elif action in wave("22"):
        done("21")
        for d, s in measured_lane(i):
            run_eval(d, s, "core")
        if i in (3, 4):
            run_eval(MEASURED[i - 3], 17, "grid")
        for d, s in CONTROL_JOBS[i::6]:
            run_eval(d, s, "controlled")
    elif action in wave("23", "ABCD"):
        done("21")
        if i == 0:
            oracle_study()
        else:
            bank_job(SEEDS[i - 1])
    elif action in wave("24"):
        done("21")
        if i < 2:
            ecg_bounds(("primary", "secondary")[i])
        else:
            coverage_study([["cell30"], ["cell60"], ["independent", "visible"], ["smooth"]][i - 2])
    elif action in wave("25", "ABC"):
        done("21")
        stability(SEEDS[i])
    else:
        raise RuntimeError("Invalid notebook action.")
    finish(action)


if __name__ == "__main__":
    main(sys.argv[1])
