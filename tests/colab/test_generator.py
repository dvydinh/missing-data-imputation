"""Short Colab checks for the validation-only experiment."""

import numpy as np
import pytest
import torch

from diffusion_imputation.data.cohorts import controlled_records
from diffusion_imputation.data.masks import benchmark_masks, online_masks
from diffusion_imputation.evaluation.gates import CASES, CLASSICAL, gate_table, passes_keep_rule
from diffusion_imputation.evaluation.metrics import (
    benchmark_score,
    fair_components,
    intervals,
    position_strata,
)
from diffusion_imputation.experiments.generator_data import protocol
from diffusion_imputation.models.baselines import (
    ccr_samples,
    channel_covariance,
    complete_knn,
    lead_residuals,
)
from diffusion_imputation.models.diffusion import fit_anchor_scale, interpolate
from diffusion_imputation.models.oracle import ControlledOracle
from diffusion_imputation.training.components import construct
from diffusion_imputation.training.updates import learning_rate


def test_fair_scores_and_exact_interval_indices():
    target = np.array([1.0])
    errors, _, _ = fair_components(target, np.array([[0.0], [2.0]]))
    assert errors["mse"][0] == 0 and errors["fair_mse"][0] == -1
    assert errors["fair_crps"][0] == 0
    result = intervals(target, np.arange(1, 40)[:, None])
    assert result["coverage90"] == 0
    assert [result[f"width{level}"] for level in (90, 80, 50)] == [36, 32, 20]
    assert intervals(target, np.arange(1, 20)[:, None])["coverage90"] == 1


def test_strata_and_degenerate_scores():
    mask = np.array([[[0, 1, 0, 0, 1], [0, 0, 0, 0, 0]]], dtype=float).repeat(2, 0)
    strata = position_strata(mask)
    assert strata["gap"][:4].tolist() == [1, 2, 2, 5]
    assert strata["distance"][:4].tolist() == [1, 1, 1, -1]
    truth = np.ones_like(mask)
    scale = np.ones((1, 2, 1)) * 2
    result = benchmark_score(truth, mask, mask[:, None], ["a", "b"], scale, strata)
    assert result["metrics"]["fair_crps"] == result["metrics"]["mae"] == 1
    assert result["metrics"]["fair_energy"] == pytest.approx(1.0)
    assert result["metrics"]["fair_mse_native"] == 4
    assert result["rank_histogram"] is None
    assert result["realism"]["amplitude"]["ratio"] is None
    draws = np.repeat(mask[:, None], 19, 1)
    result = benchmark_score(truth, mask, draws, ["a", "b"], scale, strata)
    assert result["rank_histogram"][-1] == result["hidden"]
    draws[0, 0, 0, 1] = 0
    with pytest.raises(ValueError, match="Visible"):
        benchmark_score(truth, mask, draws, ["a", "b"], scale, strata)


def test_masks_and_anchor():
    shape = (16, 4, 64)
    block = benchmark_masks(shape, "block", 0.5, 17)
    assert np.array_equal(block, benchmark_masks(shape, "block", 0.5, 17))
    assert np.all((block == 0).sum(-1) == 32)
    assert np.all((np.diff(block, axis=-1) != 0).sum(-1) <= 2)
    blackout = benchmark_masks(shape, "blackout", 0.5, 17)
    assert (blackout == blackout[:, :1]).all()
    assert torch.count_nonzero(online_masks(torch.ones(shape), 1.0)) == 0
    y = torch.tensor([[[0.0, 2, 0, 6, 0], [0.0, 0, 0, 0, 0]]])
    anchor, distance = interpolate(y, (y != 0).float())
    assert anchor.tolist() == [[[2, 2, 4, 6, 6], [0, 0, 0, 0, 0]]]
    assert distance[0, 0].tolist() == [1, 0, 1, 0, 1]
    scale, count = fit_anchor_scale(np.array([[[1, 3, 5]]], np.float32), "cpu", 1, lambda x: x == 1)
    assert count[0, 1] == 1 and scale[0, 1] == 2 and scale[0, 2] == 4


@pytest.mark.parametrize("kind", ["gaussian", "mixture", "student_t"])
def test_temporal_control(kind):
    shape = (8, 4, 16)
    x = controlled_records(np.random.default_rng(123), shape, kind, 0.9)
    mask = benchmark_masks(shape, "block", 0.5, 1)
    scale = np.ones((1, 4, 1))
    oracle = ControlledOracle(kind, np.zeros_like(scale), scale, shape[1:], 17, time_rho=0.9)
    assert oracle.covariance[0, 17] == pytest.approx(0.63)
    samples = oracle.sample(x * mask, mask, 3)
    np.testing.assert_array_equal(samples * mask[:, None], np.repeat((x * mask)[:, None], 3, axis=1))
    assert np.isfinite(samples).all()


def test_singular_ccr_empty_instant_and_limb_algebra():
    x = np.arange(1, 9, dtype=np.float32).reshape(2, 1, 4)
    pair = np.concatenate([x, 2 * x], axis=1)
    mask = np.zeros_like(pair)
    mask[:, 0, 1:] = 1
    estimate = ccr_samples(channel_covariance(pair), pair * mask, mask, np.ones_like(pair[:, None]))
    np.testing.assert_allclose(estimate[:, 0, 1, 1:], pair[:, 1, 1:])
    assert np.all(estimate[:, 0, :, 0] == 1)
    assert np.all(complete_knn(pair, pair * mask, mask)[:, 0] * mask == pair * mask)
    i, ii = x, x[..., ::-1]
    leads = np.concatenate([i, ii, ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2], 1)
    scale = np.arange(1, 7)[None, :, None]
    assert lead_residuals(leads / scale, np.zeros_like(scale), scale, 0.03)["mark_determined"]


@pytest.mark.parametrize("name", ["diffusion", "regressor"])
def test_visible_values_and_no_hidden_conditioning(name):
    options = dict(width=16, heads=2, layers=1, patch_size=2, diffusion_steps=4, sampling_steps=2)
    model = construct(name, (2, 8), dict(options, anchored=True, sample_fp32=True)).eval()
    x = torch.randn(3, 2, 8)
    mask = torch.zeros_like(x)
    mask[:, :, :3] = 1
    if name == "diffusion":
        model.anchor_scale.fill_(0.2)
        anchor, scale = model.coordinates(x * 0, mask * 0)
        assert (anchor == 0).all() and (scale == 1).all()
    assert torch.isfinite(model.loss(x, mask))
    torch.manual_seed(3)
    original = model.sample(x * mask, mask, 3)
    torch.manual_seed(3)
    altered = model.sample(x * mask + (1 - mask) * 99, mask, 3)
    assert torch.equal(original, altered)
    assert (original * mask[:, None] == (x * mask)[:, None]).all()


def test_schedule_and_paired_gate():
    config = dict(protocol(), dataset="ptbxl")
    assert learning_rate(1000, config) == config["peak_lr"]
    assert learning_rate(12000, config) == 0.0
    cases = {case: {"difference": -1.0, "paired_record_se": 0.1} for case in CASES}
    assert passes_keep_rule(cases)
    cases["entry"]["difference"] = 0.3
    assert not passes_keep_rule(cases)
    methods = (*CLASSICAL, "R0", "R1", "R2", "R3", "R4")
    scores = {name: {case: [1.0] * 4 for case in CASES} for name in methods}
    scores["R1"] = {case: [0.5] * 4 for case in CASES}
    groups = ["a", "a", "b", "c"]
    assert gate_table(scores, groups, config)["verdict"] == "pass"
    scores["R1"]["entry"] = [1.3] * 4
    assert gate_table(scores, groups, config)["verdict"] == "stop_mnar"
    for name in ["R0", "R1", "R2", "R3", "R4"]:
        scores[name]["entry"] = [1.3] * 4
    assert gate_table(scores, groups, config)["verdict"] == "entry_exception"
