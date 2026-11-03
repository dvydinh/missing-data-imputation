from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def load_config(path: Path, job_id: str | None = None) -> dict:
    config = json.loads(path.read_text())
    if job_id:
        matches = [job for job in config.pop("jobs") if job["job_id"] == job_id]
        if len(matches) != 1:
            raise ValueError(f"Unknown or duplicate job: {job_id}")
        config.update(matches[0])
    elif "jobs" in config:
        raise ValueError("Select a job with --job.")
    for key in ("study_id", "job_id"):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", config[key]):
            raise ValueError(f"Invalid identifier: {key}")
    if config["dataset"] not in {"controlled", "ptbxl", "gas"}:
        raise ValueError("Unsupported dataset")
    for key in ("batch_size", "epochs", "diffusion_steps", "prior_draws", "cells", "mask_count"):
        if config[key] < 1:
            raise ValueError(f"{key} must be positive")
    if not 0 < config["missing_rate"] < 1 or config["gamma"] < 1:
        raise ValueError("Invalid missing rate or sensitivity parameter")
    if not 0 < config["confidence_alpha"] < 1:
        raise ValueError("Invalid confidence level")
    if config["width"] < 4 or config["width"] % (2 * config["heads"]):
        raise ValueError("Model width must be divisible by twice the head count")
    if "diffusion" not in config["neural_models"]:
        raise ValueError("The complete-data diffusion prior is mandatory")
    if max(config["query_masks"]) >= config["mask_count"]:
        raise ValueError("Query mask outside mask library")
    if config["mask_count"] < 2 or config["mechanism_strength"] < 0 or config["mechanism_strength"] >= 1:
        raise ValueError("Invalid mechanism configuration")
    if config["prior_tv_bound"] is not None and not 0 <= config["prior_tv_bound"] <= 1:
        raise ValueError("Prior TV bound must lie in [0, 1]")
    if config["prior_source"] not in {"oracle", "diffusion"} or config["ensemble_mechanisms"] < 1:
        raise ValueError("Invalid prior source or mechanism ensemble size")
    if config["batch_size"] > config["effective_batch_size"]:
        raise ValueError("Microbatch exceeds the effective batch size")
    if not 0 <= config["save_prediction_records"] <= config["evaluation_records"]:
        raise ValueError("Invalid prediction archive size")
    if config["prior_source"] == "oracle" and config["dataset"] != "controlled":
        raise ValueError("The oracle applies only to controlled distributions")
    return config


def phase_signature(config: dict, phase: str) -> str:
    data_keys = ["dataset", "distribution", "data_seed", "length", "channels", "cohort_limit"]
    if "time_rho" in config:
        data_keys.append("time_rho")
    train_keys = data_keys + [
        "seed",
        "width",
        "layers",
        "heads",
        "patch_size",
        "diffusion_steps",
        "sampling_steps",
        "batch_size",
        "effective_batch_size",
        "epochs",
        "patience",
        "learning_rate",
        "unconditional_probability",
        "neural_models",
        "baseline_width",
        "training_patterns",
        "training_rates",
        "training_masks_per_case",
        "training_mask_seed",
        "prior_draws",
        "prior_audit_draws",
        "autotune_batch",
        "batch_candidates",
        "memory_fraction",
        "generation_batch_size",
        "prior_generation_batch_size",
    ]
    identify_keys = train_keys + [
        "cells",
        "partition_width",
        "partition_seed",
        "feature_seed",
        "mask_seed",
        "mask_count",
        "missing_rate",
        "pattern",
        "mechanism",
        "mechanism_strength",
        "observation_seed",
        "gamma",
        "observable_features",
        "confidence_alpha",
        "prior_moment_radius",
        "query_masks",
    ]
    identify_keys += [
        "include_prior_mc_radius",
        "prior_tv_bound",
        "independent_groups_verified",
        "mechanism_class_verified",
    ]
    identify_keys += ["prior_source", "ensemble_mechanisms"]
    evaluate_keys = identify_keys + [
        "evaluation_records",
        "imputation_draws",
        "rejection_proposal_batch",
        "max_rejection_rounds",
        "save_prediction_records",
        "run_mask_guidance_baseline",
        "guidance_epochs",
        "guidance_records",
        "guidance_width",
        "guidance_batch_size",
        "guidance_scale",
    ]
    keys = {
        "prepare": data_keys,
        "train": train_keys,
        "identify": identify_keys,
        "evaluate": evaluate_keys,
    }.get(phase, sorted(config))
    payload = {key: config[key] for key in keys}
    payload["study_id"] = config["study_id"]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
