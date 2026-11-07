"""Evaluate the upstream CSDI network on the saved query-study records and masks."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ..common import cuda_device, file_hash, new_run, phase_status, require_complete, write_json
from ..data.cohorts import load_cohort
from ..training.components import atomic_checkpoint
from .metrics import score
from .query_report import verified_run

REVISION = "7f24a436f08d98853a6b43d4f7f04e5a65ecdf27"


def upstream(channels, device):
    checkout = Path("/content") / ("csdi-" + REVISION)
    if not checkout.exists():
        subprocess.run(["git", "clone", "https://github.com/ermongroup/CSDI.git", str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", REVISION], check=True)
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION or subprocess.check_output(
        ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"]
    ):
        raise RuntimeError("CSDI checkout differs from the published comparator revision.")
    sys.path.insert(0, str(checkout))
    from main_model import CSDI_base

    config = yaml.safe_load((checkout / "config/base.yaml").read_text())
    return CSDI_base(channels, config, device).to(device)


def side_info(model, mask):
    timepoints = torch.arange(mask.shape[-1], device=mask.device).expand(len(mask), -1)
    return model.get_side_info(timepoints, mask)


def csdi_loss(model, x, mask):
    return model.calc_loss(x, mask, torch.ones_like(mask), side_info(model, mask), is_train=1)


def fit_csdi(model, arrays, library, settings, run, device, seed):
    rng = np.random.default_rng(seed)
    val_rng = np.random.default_rng(seed + 1)
    batch = settings["microbatch"]
    v = arrays["validation"]
    val_ids = val_rng.choice(len(v), min(len(v), settings["validation_records"]), replace=False)
    val_masks = library[val_rng.integers(len(library), size=len(val_ids))]
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    best = float("inf")
    started = time.monotonic()
    for step in range(1, settings["updates"] + 1):
        x = torch.as_tensor(arrays["train"][rng.integers(len(arrays["train"]), size=batch)], device=device)
        mask = torch.as_tensor(library[rng.integers(len(library), size=batch)], device=device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = csdi_loss(model, x, mask)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite CSDI training loss")
        loss.backward()
        optimizer.step()
        if step % settings["validate_every"] and step != settings["updates"]:
            continue
        model.eval()
        total = 0.0
        with torch.no_grad(), torch.random.fork_rng(devices=[device.index or 0]):
            torch.manual_seed(seed + 2)
            for start in range(0, len(val_ids), batch):
                ix = val_ids[start : start + batch]
                vx = torch.as_tensor(v[ix], device=device)
                vm = torch.as_tensor(val_masks[start : start + batch], device=device)
                total += len(ix) * float(csdi_loss(model, vx, vm))
        value = total / len(val_ids)
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite CSDI validation loss")
        if value < best:
            best = value
            atomic_checkpoint(run / "csdi_best.pt", {"weights": model.state_dict(), "step": step})
        row = dict(
            step=step,
            training_loss=float(loss.detach()),
            validation_loss=value,
            seconds=time.monotonic() - started,
        )
        with (run / "training.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"CSDI update {step}: validation loss {value:.6f}", flush=True)
    state = torch.load(run / "csdi_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state["weights"])
    return model.eval()


def run_comparator(workspace, dataset, protocol):
    seed = protocol["seed"]
    job = f"{dataset}-s{seed}-block-r50"
    query = verified_run(workspace, protocol, job, "query")
    manifest = require_complete(query, "query")
    train = Path(manifest["inputs"]["train"])
    arrays, metadata = load_cohort(Path(manifest["inputs"]["data"]))
    design = json.loads((query / "query.json").read_text())
    if (
        metadata["cohort_sha256"] != design["cohort_sha256"]
        or file_hash(train / "masks.npy") != design["training_masks_sha256"]
    ):
        raise ValueError("CSDI input mismatch")
    run = new_run(
        workspace, "csdi", {**protocol, "job_id": job, "upstream_revision": REVISION}, {"query": str(query)}
    )
    print(f"CSDI run: {run}", flush=True)
    with phase_status(run):
        device = cuda_device(manifest["config"]["min_vram_gb"])
        torch.manual_seed(seed)
        model = fit_csdi(
            upstream(arrays["train"].shape[1], device),
            arrays,
            np.load(train / "masks.npy"),
            protocol["csdi"],
            run,
            device,
            seed,
        )
        with np.load(query / "design.npz") as targets:
            ix, masks = targets["test_indices"], targets["mask_library"]
        truth, groups = arrays["test"][ix], arrays["test_groups"][ix]
        for mechanism in [*protocol["mechanisms"], "entry50_cell_mnar_positive"]:
            with np.load(query / mechanism / "observations.npz") as obs:
                case_masks = obs["masks"] if "masks" in obs else masks
                mask = case_masks[obs["test_mask_ids"]]
            values = truth * mask
            predictions = []
            torch.manual_seed(seed + 920)
            with torch.no_grad():
                for start in range(0, len(values), protocol["csdi"]["microbatch"]):
                    end = start + protocol["csdi"]["microbatch"]
                    m = torch.as_tensor(mask[start:end], device=device)
                    y = torch.as_tensor(values[start:end], device=device)
                    raw = model.impute(y, m, side_info(model, m), protocol["endpoint_draws"])
                    predictions.append(torch.where(m[:, None].bool(), y[:, None], raw).cpu().numpy())
            draws = np.concatenate(predictions)
            result = score(truth, values, mask, draws, groups, arrays["scale"], seed)
            write_json(run / f"{mechanism}.json", result)
            np.savez_compressed(run / f"{mechanism}.npz", examples=draws[:2], test_indices=ix[:2])
        write_json(
            run / "artifacts.json",
            {
                p.name: file_hash(p)
                for p in run.iterdir()
                if p.is_file() and p.name not in {"manifest.json", "status.json"}
            },
        )
    print(f"Completed comparator: {run}", flush=True)
