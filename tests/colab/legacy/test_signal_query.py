import numpy as np

from diffusion_imputation.identification.features import ObservableFeatures
from diffusion_imputation.identification.query import SignalQuery, paired_endpoint_check
from diffusion_imputation.legacy.query_study import (
    analyze_reference,
    fit_direct_predictor,
    proxy_values,
    residual_audit,
    simulated_observations,
)


def test_finite_endpoints_and_residual_identity():
    # The first coordinate is observed under mask zero. The final hidden value determines the event.
    x = np.array([[[v, 0, e]] for v in (-1, 1) for e in (0, 1)], dtype=np.float32)
    x = np.repeat(x, 8, axis=0)
    groups = np.arange(len(x))
    masks = np.array([[[1, 0, 0]], [[0, 1, 1]]], dtype=np.float32)
    query = SignalQuery(0, masks[0, 0].astype(bool), 0, 0.5, "gas")
    features = ObservableFeatures.create(masks, 2, 17)
    ids = np.tile([0, 1], len(x) // 2)
    observed = x * masks[ids]
    cells = np.repeat(np.arange(4), 8)
    test_h = {k: np.full(len(x), 0.4) for k in ("interpolation", "direct", "diffusion")}
    obs_h = {k: v[ids == 0] for k, v in test_h.items()}
    config = dict(cells=4, confidence_alpha=0.05, gamma=2, observable_features=2)
    modes = ["box", "observable", "interpolation", "direct", "diffusion"]
    rows, witnesses = analyze_reference(
        x,
        cells,
        test_h,
        observed,
        ids,
        obs_h,
        groups,
        features,
        query,
        config,
        dict(query_mask=0, feature_modes=modes),
    )
    assert len(witnesses) == 12
    lower = {r["mode"]: r["finite_endpoint"] for r in rows if r["side"] == "lower"}
    upper = {r["mode"]: r["finite_endpoint"] for r in rows if r["side"] == "upper"}
    for child in modes[1:]:
        assert lower[child] >= lower["box"] - 1e-7
        assert upper[child] <= upper["box"] + 1e-7
    uniform = {f"diffusion_{s}": np.full((4, 2), 0.5) for s in ("lower", "upper")}
    result = residual_audit(x, cells, test_h, query, 0, observed[ids == 0], len(ids), obs_h, uniform, groups)
    assert all(np.isclose(row["residual_plugin"], 0.5) for row in result)
    assert all(np.isclose(row["direct_reference_rate"], 0.5) for row in result)


def test_context_weights_and_masked_query():
    x = np.array([[[1, 0, 2]], [[4, 0, 0]]], dtype=np.float32)
    mask = np.array([[[1, 0, 0]], [[0, 1, 0]]], dtype=np.float32)
    q = SignalQuery.fit(x, mask[0], dict(channel=0, context_quantile=0.5, event_quantile=0.75), "ptbxl")
    assert np.array_equal(q.context(x), q.context(x * mask[0]))
    assert q.event(x).tolist() == [True, False]
    obs, ids, probabilities = simulated_observations(
        x, mask, None, "amplitude_selection", dict(mechanism_strength=0.6), 1, 1
    )
    assert np.array_equal(obs, x * mask[ids])
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert probabilities[0, 0] > probabilities[1, 0]
    audit = paired_endpoint_check(
        np.array([0, 1]), np.array([1, 1]), np.array([0.75, 0.25]), np.array([1, 2]), 20, 17
    )
    assert audit["reference_frequency"] == 0.25
    assert audit["paired_difference"] == 0.75


def test_direct_predictor_uses_only_visible_values():
    train = np.arange(36, dtype=np.float32).reshape(12, 1, 3)
    mask = np.array([[1, 0, 0]], dtype=np.float32)
    query = SignalQuery(0, mask[0].astype(bool), 0.0, 15.0, "ptbxl")
    train[::2, 0, -1] += 40
    direct = fit_direct_predictor(train, mask, query, {"n_estimators": 4, "min_samples_leaf": 1}, 17)

    def draws(observed, visible, count):
        return np.repeat(observed[:, None], count, axis=1)

    before = proxy_values(train, mask, query, draws, 2, direct)["direct"]
    changed = np.where(mask, train, -999)
    after = proxy_values(changed, mask, query, draws, 2, direct)["direct"]
    assert np.array_equal(before, after)
    assert np.all((0 <= before) & (before <= 1))
