"""Colab experiment for signal-event bounds under competing missingness mechanisms."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor

from ..common import cuda_device, file_hash, new_run, phase_status, require_colab, write_json
from ..data.cohorts import load_cohort
from ..data.masks import mask_library, observe
from ..identification.features import ObservableFeatures, Partition
from ..identification.program import ZeroProbabilityContextError, fit_program, uniform_prior_radius
from ..identification.query import SignalQuery, add_moment, box_only, coefficient, paired_endpoint_check
from ..models.baselines import classical_samples
from ..sampling.witness import sample_witness
from .config import load_config
from .metrics import score
from .pipeline import compatible_input
from .runner import execute, latest
from .training import load_model, sampler


def training_run(root, workspace, dataset, seed):
    source = root / "configs/legacy/stage1/confirmatory.json"
    job = f"{dataset}-s{seed}-entry-r10"
    standard = load_config(source, job)
    grouped = dict(standard, batch_size=512, autotune_batch=False, log_every=1)
    for config in (grouped, standard):
        train = latest(workspace, config, "train")
        if train is not None:
            print(f"Using complete training run: {train}", flush=True)
            return config, train
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "training.json"
        spec = json.loads(source.read_text())
        spec.update(log_every=1)
        path.write_text(json.dumps(spec))
        train = execute(path, job, workspace, "train", allow_prerequisites=True)
    return standard, train


def sample_indices(indices, limit, rng):
    return np.sort(rng.choice(indices, min(limit, len(indices)), replace=False))


def calibration_split(arrays, limit, rng):
    groups = arrays["calibration_groups"]
    labels = rng.permutation(np.unique(groups))
    if len(labels) < 2:
        raise ValueError("Separate complete-reference and masked-calibration groups are required.")
    reserved = np.isin(groups, labels[: len(labels) // 2])
    reference = sample_indices(np.flatnonzero(reserved), limit, rng)
    return reference, np.flatnonzero(~reserved)


def fit_direct_predictor(train, mask, query, settings, seed):
    model = ExtraTreesRegressor(**settings, random_state=seed, n_jobs=2)
    return model.fit(train[:, mask.astype(bool)], query.event(train).astype(float))


def proxy_values(records, mask, query, draw, draws, direct):
    """All predictors receive the same observed entries. Chunk generation bounds host memory."""
    interpolation, diffusion, probabilities = [], [], []
    for begin in range(0, len(records), 8):
        x = records[begin : begin + 8] * mask
        m = np.broadcast_to(mask, x.shape).copy()
        probabilities.extend(direct.predict(x[:, mask.astype(bool)]))
        values = x[:, query.channel].copy()
        positions = np.arange(values.shape[-1])
        for row in values:
            row[:] = np.interp(positions, positions[query.visible], row[query.visible])
        hidden = values[:, ~query.visible]
        if query.dataset == "gas":
            statistic = np.abs(hidden[:, -1] - hidden[:, 0])
        else:
            statistic = np.ptp(hidden, axis=1)
        interpolation.extend(statistic > query.event_cut)
        diffusion.extend(query.event(draw(x, m, draws)).mean(axis=1))
    return {
        "interpolation": np.asarray(interpolation),
        "diffusion": np.asarray(diffusion),
        "direct": np.asarray(probabilities),
    }


def simulated_observations(x, masks, partition, mechanism, config, seed, amplitude_cut):
    if mechanism == "cell_mnar_positive":
        return observe(
            x, masks, mechanism, seed, config["mechanism_strength"], partition, return_probabilities=True
        )
    if mechanism != "amplitude_selection":
        raise ValueError(mechanism)
    # Prefer templates that conceal a high-amplitude part of the first channel.
    peaks = np.column_stack([np.abs(x[:, 0, mask[0] == 0]).max(axis=1) for mask in masks])
    logits = np.tanh(peaks - amplitude_cut)
    soft = np.exp(logits)
    soft /= soft.sum(axis=1, keepdims=True)
    probabilities = (1 - config["mechanism_strength"]) / len(masks) + config["mechanism_strength"] * soft
    ids = (np.random.default_rng(seed).random((len(x), 1)) > probabilities.cumsum(axis=1)).sum(axis=1)
    ids = np.minimum(ids, len(masks) - 1)
    return x * masks[ids], ids, probabilities


def analyze_reference(
    reference, ref_cells, ref_h, observed, ids, obs_h, groups, features, query, config, protocol
):
    mid = protocol["query_mask"]
    n = len(reference)
    context = query.context(reference)
    event = query.event(reference)
    selected = ids == mid
    visible_context = query.context(observed[selected])
    b_context = float(visible_context.sum() / len(ids))
    counts = np.unique(groups, return_counts=True)[1]
    units = float(counts.sum() ** 2 / np.square(counts).sum())
    # This is a prespecified finite-reference restriction. It does not cover prior model error.
    k = len(features.masks) * (config["observable_features"] + 2) + 3
    alpha = config["confidence_alpha"] / 2
    u = min(1, config["gamma"] / len(features.masks))
    mc = uniform_prior_radius(config["cells"], k, n, u, alpha)
    base = fit_program(
        reference, ref_cells, observed, ids, features, config["cells"], alpha, config["gamma"], mc, units
    )
    tolerance = float(np.sqrt(2 * np.log(2 * k / alpha) / units) + mc)
    base.radius[:] = tolerance
    numerator = coefficient(context * event, ref_cells, base, mid)
    denominator = coefficient(context, ref_cells, base, mid)
    ordinary = add_moment(base, denominator, b_context, tolerance)
    programs = {"box": box_only(base), "observable": ordinary}
    proxy_rows = {}
    for name, proxy in ref_h.items():
        moment = coefficient(context * proxy, ref_cells, base, mid)
        observed_moment = float(np.sum(visible_context * obs_h[name]) / len(ids))
        programs[name] = add_moment(ordinary, moment, observed_moment, tolerance)
        proxy_rows[name] = moment, observed_moment
    rows, witnesses = [], {}
    # A common feasible set lets us compare the three plug-in estimators at equal information.
    for name in protocol["feature_modes"]:
        prog = programs[name]
        common = dict(
            mode=name,
            reference_n=n,
            reference_context=int(context.sum()),
            calibration_n=len(ids),
            calibration_context=int(visible_context.sum()),
            calibration_context_mass=b_context,
            observed_context_supported=bool(b_context > 0),
            calibration_effective_groups=units,
            moment_tolerance=tolerance,
            population_certificate="not_established",
        )
        endpoints = {}
        try:
            for side in ("lower", "upper"):
                weights, value = prog.fractional_bound(numerator, denominator, side == "upper")
                row = dict(
                    common,
                    side=side,
                    finite_endpoint=value,
                    status="estimated",
                    fitted_context_mass=float((denominator * weights).sum()),
                    max_constraint_violation=prog.violation(weights),
                )
                if name in proxy_rows and b_context > 0:
                    moment, observed_moment = proxy_rows[name]
                    row["residual_plugin_at_witness"] = float(
                        (observed_moment + ((numerator - moment) * weights).sum()) / b_context
                    )
                if name == "diffusion" and b_context > 0:
                    for proxy_name in ("zero", *proxy_rows):
                        moment, b_h = proxy_rows.get(proxy_name, (0.0, 0.0))
                        _, residual_opt = prog.solve((numerator - moment).ravel(), maximize=side == "upper")
                        row[f"plugin_{proxy_name}"] = float((b_h + residual_opt) / b_context)
                endpoints[side] = (row, weights)
        except ZeroProbabilityContextError:
            rows.append(dict(common, status="undefined_context"))
            continue
        except RuntimeError as error:
            if "problem is infeasible" not in str(error).lower():
                raise
            rows.append(dict(common, status="infeasible", reason=str(error)))
            continue
        width = endpoints["upper"][0]["finite_endpoint"] - endpoints["lower"][0]["finite_endpoint"]
        for side, (row, weights) in endpoints.items():
            rows.append(dict(row, width=width))
            witnesses[f"{name}_{side}"] = weights
    if "diffusion_lower" in witnesses:
        model = programs["diffusion"]
        for label, weights in (("center", model.center()), ("point_fit", model.point_fit())):
            mass = float((denominator * weights).sum())
            witnesses[label] = weights
            rows.append(
                dict(
                    mode=label,
                    side="point",
                    status="point_comparator",
                    finite_endpoint=float((numerator * weights).sum() / mass),
                    max_constraint_violation=model.violation(weights),
                    maximum_departure_from_uniform=float(np.abs(weights - 1 / model.masks).max()),
                )
            )
    return rows, witnesses


def residual_audit(test, cells, test_h, query, mid, observed_selected, n_cal, obs_h, witnesses, groups):
    context = query.context(test)
    fitted_context = query.context(observed_selected)
    b = fitted_context.sum() / n_cal
    event = query.event(test)
    rows = []
    for side in ("lower", "upper"):
        key = f"diffusion_{side}"
        if key not in witnesses:
            rows.append(dict(side=side, status="unavailable_witness"))
            continue
        weights = witnesses[key][cells, mid] * context
        for name in ("zero", *test_h):
            h = np.zeros(len(test)) if name == "zero" else test_h[name]
            obs_term = 0 if name == "zero" else (obs_h[name] * fitted_context).sum() / n_cal
            residual = weights * (event.astype(float) - h)
            denominator = weights.mean()
            rows.append(
                dict(
                    side=side,
                    proxy=name,
                    status="estimated" if b else "undefined_observed_context",
                    calibration_denominator=float(b),
                    reference_denominator=float(denominator),
                    calibration_term=float(obs_term),
                    reference_residual=float(residual.mean()),
                    reference_residual_sd=float(residual.std(ddof=1)),
                    reference_groups=len(np.unique(groups)),
                    direct_reference_rate=float((weights * event).mean() / denominator)
                    if denominator
                    else None,
                    residual_plugin=float((obs_term + residual.mean()) / b) if b else None,
                )
            )
    return rows


def endpoint_audit(
    truth, groups, indices, partition, masks, query, witnesses, draw, config, protocol, folder
):
    mid = protocol["query_mask"]
    selected = query.context(truth)
    if not selected.any():
        return [{"status": "no_heldout_context"}]
    x = truth[selected]
    observed = x * masks[mid]
    ids = np.full(len(x), mid, dtype=int)
    cells = partition.predict(x)
    rows = []
    for key, side in (
        ("diffusion_lower", "lower"),
        ("diffusion_upper", "upper"),
        ("center", "point"),
        ("point_fit", "point"),
    ):
        mode = "diffusion" if side != "point" else key
        if key not in witnesses:
            rows.append(dict(mode=mode, side=side, status="unavailable_witness"))
            continue
        pi = witnesses[key]
        torch.manual_seed(config["seed"] + 513)
        draws, info = sample_witness(
            draw,
            observed,
            masks,
            ids,
            partition,
            pi,
            protocol["endpoint_draws"],
            config["seed"] + 514,
            proposal_batch=16,
            max_rounds=512,
        )
        rate = query.event(draws).mean(axis=1)
        weights = pi[cells, mid]
        complete_event = query.event(x)
        check = paired_endpoint_check(
            complete_event,
            rate,
            weights,
            groups[selected],
            protocol["bootstrap_repetitions"],
            config["seed"] + 515,
        )
        path = folder / f"endpoint_{key}.npz"
        np.savez_compressed(
            path,
            test_indices=indices[selected],
            context_weights=weights,
            event=complete_event,
            generated_rate=rate,
            groups=groups[selected],
            examples=draws[:2],
            proposals=info["proposals_per_record"],
        )
        rows.append(dict(side=side, mode=mode, status="estimated", **check, artifact_sha256=file_hash(path)))
    return rows


def score_imputations(
    config, protocol, arrays, draw, model_draw, test, test_obs, test_masks, test_groups, folder
):
    benchmark = {}
    for name in ("mean", "knn", "interpolation", *config["neural_models"]):
        print(f"Scoring {name}.", flush=True)
        if name in config["neural_models"]:
            sample = draw if name == "diffusion" else model_draw(name)
            pred = sample(test_obs, test_masks, protocol["endpoint_draws"])
        else:
            pred = classical_samples(name, arrays["train"], test_obs, test_masks)
        benchmark[name] = score(
            test, test_obs, test_masks, pred, test_groups, arrays["scale"], config["seed"]
        )
    write_json(folder / "imputation_metrics.json", benchmark)


def run_dataset(root, workspace, dataset, protocol):
    device = cuda_device(95)
    config, train = training_run(root, workspace, dataset, protocol["seed"])
    manifest = compatible_input(train, config, "train")
    data = Path(manifest["inputs"]["data_run"])
    compatible_input(data, config, "prepare")
    arrays, metadata = load_cohort(data)
    artifacts = json.loads((train / "training_artifacts.json").read_text())
    if artifacts["cohort_sha256"] != metadata["cohort_sha256"]:
        raise ValueError("Cohort and checkpoint lineage differ")
    prior_path = train / "prior_samples.npz"
    if file_hash(prior_path) != artifacts["prior_sha256"]:
        raise ValueError("Training prior hash mismatch")

    def model_draw(name):
        path = train / f"{name}_best.pt"
        if file_hash(path) != artifacts["checkpoint_sha256"][name]:
            raise ValueError(f"Invalid checkpoint: {name}")
        return sampler(load_model(path, device, metadata["cohort_sha256"]), device, 2)

    draw = model_draw("diffusion")
    job = f"{dataset}-s{protocol['seed']}-block-r50"
    run_config = {**config, **protocol, "job_id": job}
    run = new_run(workspace, "query", run_config, {"train": str(train), "data": str(data)})
    print(f"Query run: {run}", flush=True)
    with phase_status(run):
        rng = np.random.default_rng(config["data_seed"] + 810)
        torch.manual_seed(config["seed"] + 810)
        masks = mask_library(
            config["channels"],
            config["length"],
            config["mask_count"],
            protocol["missing_rate"],
            protocol["pattern"],
            config["mask_seed"],
        )
        mid = protocol["query_mask"]
        mask = masks[mid]
        partition = Partition.fit(
            arrays["train"], config["cells"], config["partition_width"], config["partition_seed"]
        )
        features = ObservableFeatures.create(masks, config["observable_features"], config["feature_seed"])
        query = SignalQuery.fit(arrays["train"], mask, protocol, dataset)
        direct = fit_direct_predictor(
            arrays["train"], mask, query, protocol["direct_predictor"], config["seed"]
        )
        amplitude_cut = float(np.median(np.abs(arrays["train"][:, 0, :]).max(axis=1)))
        ref_idx, cal_idx = calibration_split(arrays, protocol["reference_limit"], rng)
        test_idx = sample_indices(np.arange(len(arrays["test"])), protocol["test_limit"], rng)
        test = arrays["test"][test_idx]
        test_groups = arrays["test_groups"][test_idx]
        reference = arrays["calibration"][ref_idx]
        with np.load(prior_path) as prior:
            population = prior["samples"]
            prior_idx = sample_indices(np.arange(len(population)), len(reference), rng)
            generated = population[prior_idx]
        np.savez_compressed(
            run / "design.npz",
            mask_library=masks,
            reference_indices=ref_idx,
            calibration_indices=cal_idx,
            test_indices=test_idx,
            prior_indices=prior_idx,
        )
        write_json(
            run / "query.json",
            {
                "context_cut": query.context_cut,
                "event_cut": query.event_cut,
                "amplitude_cut": amplitude_cut,
                "channel": query.channel,
                "cohort_sha256": metadata["cohort_sha256"],
                "checkpoint_sha256": artifacts["checkpoint_sha256"],
                "prior_sha256": artifacts["prior_sha256"],
                "training_masks_sha256": file_hash(train / "masks.npy"),
            },
        )
        partition.save(run / "partition.npz")
        inputs = {}
        diagnostics = {}
        for label, x in (
            ("heldout_complete_reference", reference),
            ("learned_prior", generated),
            ("test", test),
        ):
            diagnostics[label] = {
                "n": len(x),
                "context_fraction": float(query.context(x).mean()),
                "event_fraction": float(query.event(x).mean()),
                "query_event_quantiles": np.quantile(query.event_value(x), [0.1, 0.5, 0.9]).tolist(),
                "first_difference_rms": float(np.sqrt(np.square(np.diff(x, axis=-1)).mean())),
            }
        write_json(run / "prior_diagnostics.json", diagnostics)
        for name, x in (("complete", reference), ("diffusion", generated)):
            print(f"Preparing {name} reference features ({len(x)} records).", flush=True)
            inputs[name] = (
                x,
                partition.predict(x),
                proxy_values(x, mask, query, draw, protocol["proxy_draws"], direct),
            )
        test_h = proxy_values(test, mask, query, draw, protocol["proxy_draws"], direct)
        entry = mask_library(
            config["channels"],
            config["length"],
            config["mask_count"],
            protocol["missing_rate"],
            "entry",
            config["mask_seed"],
        )
        benchmark_folder = run / "entry50_cell_mnar_positive"
        benchmark_folder.mkdir()
        entry_obs, entry_ids = observe(
            test,
            entry,
            "cell_mnar_positive",
            config["observation_seed"] + 1,
            config["mechanism_strength"],
            partition,
        )
        np.savez_compressed(benchmark_folder / "observations.npz", test_mask_ids=entry_ids, masks=entry)
        score_imputations(
            config,
            protocol,
            arrays,
            draw,
            model_draw,
            test,
            entry_obs,
            entry[entry_ids],
            test_groups,
            benchmark_folder,
        )
        for mechanism in protocol["mechanisms"]:
            print(f"Evaluating {dataset}, {mechanism}.", flush=True)
            options = (config, config["observation_seed"], amplitude_cut)
            observed, ids, _ = simulated_observations(
                arrays["calibration"][cal_idx], masks, partition, mechanism, *options
            )
            obs_h = proxy_values(observed[ids == mid], mask, query, draw, protocol["proxy_draws"], direct)
            folder = run / mechanism
            folder.mkdir()
            test_obs, test_ids, test_probabilities = simulated_observations(
                test, masks, partition, mechanism, config, config["observation_seed"] + 1, amplitude_cut
            )
            oracle_weights = test_probabilities[:, mid] * query.context(test)
            oracle_mass = float(oracle_weights.sum())
            oracle_rate = float(oracle_weights @ query.event(test) / oracle_mass) if oracle_mass else None
            test_masks = masks[test_ids]
            np.savez_compressed(
                folder / "observations.npz",
                calibration_mask_ids=ids,
                test_mask_ids=test_ids,
                test_query_mask_probability=test_probabilities[:, mid],
            )
            score_imputations(
                config, protocol, arrays, draw, model_draw, test, test_obs, test_masks, test_groups, folder
            )
            for name in protocol["reference_sources"]:
                results, witnesses = analyze_reference(
                    *inputs[name],
                    observed,
                    ids,
                    obs_h,
                    arrays["calibration_groups"][cal_idx],
                    features,
                    query,
                    config,
                    protocol,
                )
                dest = folder / name
                dest.mkdir()
                actual_context = (test_ids == mid) & query.context(test)
                heldout = int(actual_context.sum())
                frequency = float(query.event(test[actual_context]).mean()) if heldout else None
                box_width = next((r["width"] for r in results if r["mode"] == "box" and "width" in r), None)
                lower_by_mode = {
                    row["mode"]: row["finite_endpoint"] for row in results if row.get("side") == "lower"
                }
                upper_by_mode = {
                    row["mode"]: row["finite_endpoint"] for row in results if row.get("side") == "upper"
                }
                for row in results:
                    row["heldout_oracle_event_rate"] = oracle_rate
                    row["heldout_oracle_context_mass"] = oracle_mass / len(test)
                    mode = row["mode"]
                    if oracle_rate is not None and mode in lower_by_mode and mode in upper_by_mode:
                        row["contains_heldout_oracle"] = (
                            lower_by_mode[mode] - 1e-9 <= oracle_rate <= upper_by_mode[mode] + 1e-9
                        )
                    row["heldout_deployment_context"] = heldout
                    row["heldout_deployment_frequency"] = frequency
                    if box_width is not None and "width" in row:
                        row["width_reduction_from_box"] = box_width - row["width"]
                write_json(dest / "bounds.json", results)
                np.savez_compressed(dest / "witnesses.npz", **witnesses)
                residuals = residual_audit(
                    test,
                    partition.predict(test),
                    test_h,
                    query,
                    mid,
                    observed[ids == mid],
                    len(ids),
                    obs_h,
                    witnesses,
                    test_groups,
                )
                write_json(dest / "residuals.json", residuals)
                audit = endpoint_audit(
                    test,
                    test_groups,
                    test_idx,
                    partition,
                    masks,
                    query,
                    witnesses,
                    draw,
                    config,
                    protocol,
                    dest,
                )
                for item in audit:
                    if item["status"] == "estimated":
                        lp = next(
                            row["finite_endpoint"]
                            for row in results
                            if row["mode"] == item["mode"] and row.get("side") == item["side"]
                        )
                        item["finite_endpoint"] = lp
                        item["generated_minus_fitted_endpoint"] = item["generated_frequency"] - lp
                write_json(dest / "audit.json", audit)
        files = {
            str(p.relative_to(run)): file_hash(p)
            for p in run.rglob("*")
            if p.is_file() and p.name not in {"manifest.json", "status.json"}
        }
        write_json(run / "artifacts.json", files)
    return run


def main():
    require_colab()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["gas", "ptbxl", "controls", "report", "csdi-gas", "csdi-ptbxl"])
    parser.add_argument("--workspace", type=Path, default=Path("/content/drive/MyDrive/DACN_missing_data"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    protocol = json.loads((root / "configs/legacy/query_study/protocol.json").read_text())
    from .query_report import verified_run

    if args.action != "report":
        dataset = args.action.removeprefix("csdi-")
        job = f"{dataset}-s{protocol['seed']}-block-r50"
        phase = "csdi" if args.action.startswith("csdi-") else "query"
        parent = None
        if args.action == "controls":
            job, phase = "controlled-two-worlds", "controls"
        elif phase == "csdi":
            parent = verified_run(args.workspace, protocol, job, "query")
        try:
            existing = verified_run(args.workspace, protocol, job, phase, parent)
        except FileNotFoundError as error:
            if error.filename is not None:
                raise
        else:
            print(f"Reusing verified {phase}: {existing}", flush=True)
            return
    if args.action in {"gas", "ptbxl"}:
        run_dataset(root, args.workspace, args.action, protocol)
    elif args.action == "controls":
        from .query_controls import run_controls

        run_controls(args.workspace, protocol)
    elif args.action.startswith("csdi-"):
        from .query_comparator import run_comparator

        run_comparator(args.workspace, args.action.removeprefix("csdi-"), protocol)
    else:
        from .query_report import query_report

        query_report(args.workspace, protocol)


if __name__ == "__main__":
    main()
