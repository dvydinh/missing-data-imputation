from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from ..common import compatible_source, cuda_device, file_hash, require_complete, source_hash, write_json
from ..data.cohorts import load_cohort
from ..data.masks import mask_library, observe
from ..identification.features import ObservableFeatures, Partition
from ..identification.program import ZeroProbabilityContextError, fit_program, uniform_prior_radius
from ..models.baselines import classical_samples
from ..models.oracle import ControlledOracle
from ..sampling.guidance import complete_calibration, fit_guidance, guided_samples
from ..sampling.witness import sample_witness
from .config import phase_signature
from .metrics import score
from .training import fit, load_model, sampler


def compatible_input(run: Path, config: dict, phase: str):
    manifest = require_complete(run, phase)
    same_source = compatible_source(manifest["source_sha256"], phase, source_hash())
    if not same_source or manifest["phase_signature"] != phase_signature(config, phase):
        raise ValueError("Upstream source or phase configuration differs from this experiment")
    keys = ["study_id", "dataset", "data_seed", "distribution", "length", "cohort_limit"]
    if phase != "prepare":
        keys.append("seed")
    if phase == "identify":
        keys.append("job_id")
    for key in keys:
        if manifest["config"][key] != config[key]:
            raise ValueError(f"Input lineage mismatch: {key}")
    return manifest


def train(config: dict, data_run: Path, run: Path, resume_run: Path | None = None):
    compatible_input(data_run, config, "prepare")
    arrays, metadata = load_cohort(data_run)
    shape = arrays["train"].shape[1:]
    training_libraries = []
    for pattern_index, pattern in enumerate(config["training_patterns"]):
        for rate_index, rate in enumerate(config["training_rates"]):
            channels, length = shape
            count = config["training_masks_per_case"]
            if pattern == "blackout":
                count = min(count, length - max(1, round(rate * length)) + 1)
            elif pattern == "channel":
                count = min(count, math.comb(channels, min(channels - 1, max(1, round(rate * channels)))))
            training_libraries.append(
                mask_library(
                    *shape,
                    count,
                    rate,
                    pattern,
                    config["training_mask_seed"] + 100 * pattern_index + rate_index,
                )
            )
    masks = np.unique(np.concatenate(training_libraries), axis=0)
    np.save(run / "masks.npy", masks)
    for name in config["neural_models"]:
        resume = resume_run / f"{name}_last.pt" if resume_run else None
        if resume is not None and not resume.exists():
            resume = None
        fit(name, arrays, masks, config, run, metadata["cohort_sha256"], resume)
    device = cuda_device(config["min_vram_gb"])
    model = load_model(run / "diffusion_best.pt", device, metadata["cohort_sha256"])
    import torch

    torch.manual_seed(config["seed"] + 9000)
    torch.cuda.manual_seed_all(config["seed"] + 9000)
    draw = sampler(model, device, config["prior_generation_batch_size"])
    empty = np.zeros((config["prior_draws"], *shape), dtype=np.float32)
    prior = draw(empty, empty, 1)[:, 0]
    np.savez_compressed(run / "prior_samples.npz", samples=prior)
    audit_empty = np.zeros((config["prior_audit_draws"], *shape), dtype=np.float32)
    np.savez_compressed(run / "prior_audit_samples.npz", samples=draw(audit_empty, audit_empty, 1)[:, 0])
    if config["dataset"] == "controlled":
        oracle = ControlledOracle(
            config["distribution"],
            arrays["mean"],
            arrays["scale"],
            shape,
            config["seed"] + 9000,
            time_rho=config.get("time_rho", 0.0),
        )
        np.savez_compressed(run / "oracle_prior_samples.npz", samples=oracle.sample(empty, empty, 1)[:, 0])
        np.savez_compressed(
            run / "oracle_prior_audit_samples.npz", samples=oracle.sample(audit_empty, audit_empty, 1)[:, 0]
        )
    write_json(
        run / "training_artifacts.json",
        {
            "cohort_sha256": metadata["cohort_sha256"],
            "data_run": str(data_run.resolve()),
            "prior_sha256": file_hash(run / "prior_samples.npz"),
            "prior_artifacts": {path.name: file_hash(path) for path in run.glob("*prior*samples.npz")},
            "models": config["neural_models"],
            "conditional_base": "learned_velocity_diffusion",
            "checkpoint_sha256": {
                name: file_hash(run / f"{name}_best.pt") for name in config["neural_models"]
            },
            "exact_conditional_law": False,
        },
    )


def identify(config: dict, train_run: Path, data_run: Path, run: Path):
    compatible_input(train_run, config, "train")
    compatible_input(data_run, config, "prepare")
    arrays, metadata = load_cohort(data_run)
    trained = json.loads((train_run / "training_artifacts.json").read_text())
    if trained["cohort_sha256"] != metadata["cohort_sha256"]:
        raise ValueError("Training and identification cohorts differ")
    if file_hash(train_run / "prior_samples.npz") != trained["prior_sha256"]:
        raise ValueError("Prior-sample fingerprint mismatch")
    prior_name = "oracle_prior_samples.npz" if config["prior_source"] == "oracle" else "prior_samples.npz"
    if config["prior_source"] == "oracle" and config["dataset"] != "controlled":
        raise ValueError("Known-population priors are available only for controlled data")
    if file_hash(train_run / prior_name) != trained["prior_artifacts"][prior_name]:
        raise ValueError("Selected prior artifact fingerprint mismatch")
    with np.load(train_run / prior_name, allow_pickle=False) as values:
        prior = values["samples"]
    masks = mask_library(
        *arrays["train"].shape[1:],
        config["mask_count"],
        config["missing_rate"],
        config["pattern"],
        config["mask_seed"],
    )
    if config["mechanism"] == "mar_driver":
        masks[:, 0, 0] = 1
        if len(np.unique(masks, axis=0)) != len(masks):
            raise ValueError("Keeping the MAR driver visible collapsed mask templates")
    partition = Partition.fit(
        arrays["train"], config["cells"], config["partition_width"], config["partition_seed"]
    )
    features = ObservableFeatures.create(masks, config["observable_features"], config["feature_seed"])
    observed, ids = observe(
        arrays["calibration"],
        masks,
        config["mechanism"],
        config["observation_seed"],
        config["mechanism_strength"],
        partition,
    )
    all_groups = arrays["calibration_groups"]
    unique_groups = np.unique(all_groups)
    if len(unique_groups) < 2:
        raise ValueError("Independent mechanism fitting and audit require at least two calibration groups")
    split_rng = np.random.default_rng(config["data_seed"] + 500)
    split_rng.shuffle(unique_groups)
    cut = min(len(unique_groups) - 1, max(1, int(0.8 * len(unique_groups))))
    fitting = np.isin(all_groups, unique_groups[:cut])
    audit_observed, audit_ids = observed[~fitting], ids[~fitting]
    observed, ids = observed[fitting], ids[fitting]
    # Only masked observations and mask IDs enter mechanism fitting.
    _, group_counts = np.unique(all_groups[fitting], return_counts=True)
    effective_units = float(1 / np.square(group_counts / group_counts.sum()).sum())
    upper_probability = min(1.0, config["gamma"] / len(masks))
    prior_radius = config["prior_moment_radius"]
    prior_mc_radius = uniform_prior_radius(
        config["cells"],
        len(masks) * (config["observable_features"] + 2),
        len(prior),
        upper_probability,
        config["confidence_alpha"] / 3,
    )
    if config["include_prior_mc_radius"]:
        prior_radius += prior_mc_radius
    if config["prior_tv_bound"] is not None:
        prior_radius += 2 * upper_probability * config["prior_tv_bound"]
    program = fit_program(
        prior,
        partition.predict(prior),
        observed,
        ids,
        features,
        config["cells"],
        config["confidence_alpha"] / 3,
        config["gamma"],
        prior_radius,
        effective_units,
    )
    partition.save(run / "partition.npz")
    features.save(run / "observable_features.npz")
    np.savez_compressed(run / "calibration_observed.npz", values=observed, mask_ids=ids)
    probabilities = {"center": program.center()}
    point_fit = program.point_fit()
    np.savez_compressed(run / "baseline_mechanisms.npz", point_fit=point_fit)
    generator = np.random.default_rng(config["feature_seed"] + 100)
    random_witnesses = [
        program.solve(generator.normal(size=program.cells * program.masks))[0]
        for _ in range(config["ensemble_mechanisms"])
    ]
    probabilities["averaged_feasible_mechanism"] = np.mean(random_witnesses, axis=0)
    rows = []
    cell_ids = partition.predict(prior)
    for mask_id in config["query_masks"]:
        mask = masks[mask_id]
        context = (prior * mask).sum((1, 2)) > 0
        event = (prior * (1 - mask)).sum((1, 2)) > 0
        numerator = np.zeros((config["cells"], len(masks)))
        denominator = np.zeros_like(numerator)
        numerator[:, mask_id] = np.bincount(
            cell_ids, weights=context * event, minlength=config["cells"]
        ) / len(prior)
        denominator[:, mask_id] = np.bincount(cell_ids, weights=context, minlength=config["cells"]) / len(
            prior
        )
        query = {
            "mask_id": mask_id,
            "query": "P(mean missing > 0 | mean observed > 0, mask)",
            "scope": "partition-restricted finite-prior reference",
            "prior_context_draws": int(context.sum()),
            "prior_draws": len(prior),
            "calibration_context_records": int(((ids == mask_id) & (observed.sum((1, 2)) > 0)).sum()),
        }
        try:
            lower, lo = program.fractional_bound(numerator, denominator, False)
        except ZeroProbabilityContextError as error:
            rows.append(
                {
                    **query,
                    "status": "undefined_conditioning_event",
                    "reason": str(error),
                    "lower": None,
                    "upper": None,
                    "assumption_conditional_outer_interval": None,
                    "population_certificate": "not_established",
                }
            )
            print(
                f"Mask {mask_id}: conditional bound unavailable "
                f"({query['prior_context_draws']}/{len(prior)} prior draws in context).",
                flush=True,
            )
            continue
        upper, hi = program.fractional_bound(numerator, denominator, True)
        probabilities[f"lower_m{mask_id:02d}"] = lower
        probabilities[f"upper_m{mask_id:02d}"] = upper
        numerator_flat, denominator_flat = numerator.ravel(), denominator.ravel()
        _, numerator_lo = program.solve(numerator_flat)
        _, numerator_hi = program.solve(numerator_flat, True)
        _, denominator_lo = program.solve(denominator_flat)
        _, denominator_hi = program.solve(denominator_flat, True)
        query_error = uniform_prior_radius(
            config["cells"],
            2 * len(config["query_masks"]),
            len(prior),
            upper_probability,
            config["confidence_alpha"] / 3,
            True,
        )
        if config["prior_tv_bound"] is not None:
            query_error += upper_probability * config["prior_tv_bound"]
        confidence_lower = max(0.0, numerator_lo - query_error) / (denominator_hi + query_error)
        confidence_upper = (
            min(1.0, (numerator_hi + query_error) / (denominator_lo - query_error))
            if denominator_lo > query_error
            else 1.0
        )
        rows.append(
            {
                **query,
                "status": "estimated",
                "lower": lo,
                "upper": hi,
                "assumption_conditional_outer_interval": [confidence_lower, confidence_upper],
                "population_certificate": "conditional_on_declared_assumptions"
                if (
                    config["prior_tv_bound"] is not None
                    and config["independent_groups_verified"]
                    and config["mechanism_class_verified"]
                    and config["include_prior_mc_radius"]
                )
                else "not_established",
            }
        )
    np.savez_compressed(run / "witnesses.npz", **probabilities)
    audit_name = (
        "oracle_prior_audit_samples.npz" if config["prior_source"] == "oracle" else "prior_audit_samples.npz"
    )
    if file_hash(train_run / audit_name) != trained["prior_artifacts"][audit_name]:
        raise ValueError("Prior audit artifact fingerprint mismatch")
    with np.load(train_run / audit_name, allow_pickle=False) as values:
        audit_prior = values["samples"]
    audit_program = fit_program(
        audit_prior,
        partition.predict(audit_prior),
        audit_observed,
        audit_ids,
        features,
        config["cells"],
        config["confidence_alpha"],
        config["gamma"],
    )
    audit_features = ObservableFeatures.create(
        masks, config["observable_features"], config["feature_seed"] + 1
    )
    fresh_program = fit_program(
        audit_prior,
        partition.predict(audit_prior),
        audit_observed,
        audit_ids,
        audit_features,
        config["cells"],
        config["confidence_alpha"],
        config["gamma"],
    )
    write_json(
        run / "heldout_observable_audit.json",
        {
            "fit_records": len(observed),
            "audit_records": len(audit_observed),
            "audit_prior_draws": len(audit_prior),
            "max_absolute_residual": {
                name: float(np.max(np.abs(audit_program.matrix @ p.ravel() - audit_program.target)))
                for name, p in probabilities.items()
            },
            "fresh_feature_max_absolute_residual": {
                name: float(np.max(np.abs(fresh_program.matrix @ p.ravel() - fresh_program.target)))
                for name, p in probabilities.items()
            },
            "used_to_fit_witnesses": False,
        },
    )
    np.savez_compressed(
        run / "program.npz",
        matrix=program.matrix,
        target=program.target,
        radius=program.radius,
        cells=program.cells,
        masks=program.masks,
        lower=program.lower,
        upper=program.upper,
    )
    write_json(run / "bounds.json", rows)
    write_json(
        run / "identification.json",
        {
            "train_run": str(train_run.resolve()),
            "data_run": str(data_run.resolve()),
            "cohort_sha256": metadata["cohort_sha256"],
            "witness_names": list(probabilities),
            "feasibility": {name: program.violation(p) for name, p in probabilities.items()},
            "point_estimator_calibration_violation": program.violation(point_fit),
            "certificate_scope": "finite reference and declared partition; not population or pointwise-y coverage",
            "confidence_scope": "observable calibration moments only; learned-prior transfer is not certified",
            "calibration_effective_units": effective_units,
            "prior_mc_radius": prior_mc_radius,
            "declared_prior_tv_bound": config["prior_tv_bound"],
            "prior_source": config["prior_source"],
            "files": {
                name: file_hash(run / name)
                for name in [
                    "partition.npz",
                    "observable_features.npz",
                    "witnesses.npz",
                    "baseline_mechanisms.npz",
                    "program.npz",
                    "bounds.json",
                    "heldout_observable_audit.json",
                    "calibration_observed.npz",
                ]
            },
        },
    )


def evaluate(config: dict, identify_run: Path, run: Path):
    compatible_input(identify_run, config, "identify")
    identified = json.loads((identify_run / "identification.json").read_text())
    for name, checksum in identified["files"].items():
        if file_hash(identify_run / name) != checksum:
            raise ValueError(f"Identification artifact hash mismatch: {name}")
    train_run, data_run = Path(identified["train_run"]), Path(identified["data_run"])
    compatible_input(train_run, config, "train")
    compatible_input(data_run, config, "prepare")
    arrays, metadata = load_cohort(data_run)
    if metadata["cohort_sha256"] != identified["cohort_sha256"]:
        raise ValueError("Identification and evaluation cohorts differ")
    partition = Partition.load(identify_run / "partition.npz")
    trained = json.loads((train_run / "training_artifacts.json").read_text())
    for name in config["neural_models"]:
        if file_hash(train_run / f"{name}_best.pt") != trained["checkpoint_sha256"][name]:
            raise ValueError(f"Checkpoint fingerprint mismatch: {name}")
    features = ObservableFeatures.load(identify_run / "observable_features.npz")
    masks = features.masks
    limit = min(config["evaluation_records"], len(arrays["test"]))
    evaluation_rng = np.random.default_rng(config["data_seed"] + 120)
    evaluation_indices = evaluation_rng.choice(len(arrays["test"]), limit, replace=False)
    truth, groups = arrays["test"][evaluation_indices], arrays["test_groups"][evaluation_indices]
    observed, ids = observe(
        truth,
        masks,
        config["mechanism"],
        config["observation_seed"] + 1,
        config["mechanism_strength"],
        partition,
    )
    condition = masks[ids]
    np.savez_compressed(
        run / "evaluation_targets.npz",
        truth=truth,
        observed=observed,
        mask_ids=ids,
        mask=condition,
        groups=groups,
        cohort_indices=evaluation_indices,
    )
    results = {}

    def record(name, draw_samples):
        started = time.perf_counter()
        draws, sampling_metadata = draw_samples()
        generation_seconds = time.perf_counter() - started
        path = run / f"predictions_{name}.npz"
        saved_count = min(len(draws), config["save_prediction_records"])
        indices = np.arange(saved_count)
        np.savez_compressed(path, samples=draws[indices], record_indices=indices)
        results[name] = score(truth, observed, condition, draws, groups, arrays["scale"], config["seed"])
        results[name]["predictions_sha256"] = file_hash(path)
        results[name]["generation_seconds"] = generation_seconds
        results[name]["saved_prediction_records"] = saved_count
        if sampling_metadata:
            results[name]["sampling"] = sampling_metadata
        write_json(run / "metrics.json", results)

    for name in ("mean", "knn", "interpolation"):
        record(name, lambda: (classical_samples(name, arrays["train"], observed, condition), None))
    device = cuda_device(config["min_vram_gb"])
    import torch

    torch.manual_seed(config["seed"] + 10000)
    torch.cuda.manual_seed_all(config["seed"] + 10000)
    for name in config["neural_models"]:
        model = load_model(train_run / f"{name}_best.pt", device, metadata["cohort_sha256"])
        draw = sampler(model, device, config["generation_batch_size"])
        record(name, lambda: (draw(observed, condition, config["imputation_draws"]), None))
        if name == "diffusion":
            base_model = model
    if "diffusion" not in results:
        raise ValueError("A diffusion conditional base is required")
    base = sampler(base_model, device, config["generation_batch_size"])
    if config["run_mask_guidance_baseline"]:
        with np.load(identify_run / "calibration_observed.npz", allow_pickle=False) as calibration:
            completed, labels = complete_calibration(
                base, calibration["values"], masks, calibration["mask_ids"], config
            )
        started = time.perf_counter()
        guide = fit_guidance(completed, masks, labels, base_model, config, device, config["seed"] + 10001)
        torch.cuda.synchronize()
        guide_seconds = time.perf_counter() - started
        record(
            "mask_guidance_frozen_prior",
            lambda: (
                guided_samples(
                    base_model, guide, observed, masks, ids, config["imputation_draws"], config, device
                ),
                {
                    "guidance_training_seconds": guide_seconds,
                    "calibration_records": len(labels),
                    "implementation": "single-completion frozen-prior mask classifier",
                },
            ),
        )
    if config["dataset"] == "controlled":
        oracle = ControlledOracle(
            config["distribution"],
            arrays["mean"],
            arrays["scale"],
            truth.shape[1:],
            config["seed"] + 12000,
            time_rho=config.get("time_rho", 0.0),
        )
        record(
            "known_prior_conditional",
            lambda: (oracle.sample(observed, condition, config["imputation_draws"]), None),
        )
        if config["prior_source"] == "oracle":
            base = oracle.sample
    artifacts = [("witnesses.npz", "witness", 5), ("baseline_mechanisms.npz", "estimated_mechanism", 6)]
    for filename, prefix, seed_offset in artifacts:
        with np.load(identify_run / filename, allow_pickle=False) as mechanisms:
            for name in mechanisms.files:
                weights = mechanisms[name]
                record(
                    f"{prefix}_{name}",
                    lambda: sample_witness(
                        base,
                        observed,
                        masks,
                        ids,
                        partition,
                        weights,
                        config["imputation_draws"],
                        config["seed"] + seed_offset,
                        config["rejection_proposal_batch"],
                        config["max_rejection_rounds"],
                    ),
                )
    bound_checks = []
    for bound in json.loads((identify_run / "bounds.json").read_text()):
        selected = (ids == bound["mask_id"]) & ((truth * condition).sum((1, 2)) > 0)
        events = (truth * (1 - condition)).sum((1, 2)) > 0
        frequency = float(events[selected].mean()) if selected.any() else None
        bound_checks.append(
            {
                **bound,
                "heldout_empirical_frequency": frequency,
                "heldout_records": int(selected.sum()),
                "interpretation": "diagnostic frequency; not an oracle conditional probability",
            }
        )
    write_json(run / "bound_diagnostics.json", bound_checks)
    write_json(
        run / "evaluation.json",
        {
            "identify_run": str(identify_run.resolve()),
            "target_sha256": file_hash(run / "evaluation_targets.npz"),
            "metrics_sha256": file_hash(run / "metrics.json"),
            "bounds_sha256": file_hash(run / "bound_diagnostics.json"),
            "realized_missing_fraction": float(1 - condition.mean()),
            "models": list(results),
            "config": config,
        },
    )
