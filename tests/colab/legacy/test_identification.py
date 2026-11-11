import numpy as np
import pytest

from diffusion_imputation.identification.program import MechanismProgram, ZeroProbabilityContextError
from diffusion_imputation.legacy.checks import continuous_reference_check, finite_reference_check
from diffusion_imputation.sampling.witness import sample_witness


def test_two_worlds_have_nonzero_posterior_ambiguity():
    result = continuous_reference_check()
    assert abs(result["observed_law_difference"]) < 1e-9
    assert result["opposite_conditional_means"][0] < 0 < result["opposite_conditional_means"][1]


def test_fractional_bounds_match_the_analytic_extrema():
    result = finite_reference_check()
    assert np.allclose([result["lower"], result["upper"]], [0.25, 0.75], atol=1e-7)


def test_impossible_observable_constraints_are_rejected():
    program = MechanismProgram(np.array([[1.0, 0.0]]), np.array([2.0]), np.zeros(1), 1, 2, 0, 1)
    with pytest.raises(RuntimeError, match="failed"):
        program.solve(np.zeros(2))


def test_zero_probability_context_has_no_conditional_certificate():
    program = MechanismProgram(np.zeros((1, 2)), np.zeros(1), np.zeros(1), 1, 2, 0, 1)
    with pytest.raises(ZeroProbabilityContextError, match="zero-probability"):
        program.fractional_bound(np.zeros(2), np.zeros(2), False)


def test_joint_rejection_recovers_the_analytic_weighted_probability():
    generator = np.random.default_rng(2026)

    class Partition:
        def predict(self, complete):
            return (complete[:, 0, 1] > 0).astype(int)

    def proposal(observed, mask, draws):
        samples = np.repeat(observed[:, None], draws, axis=1)
        samples[:, :, 0, 1] = generator.choice([-1, 1], size=(len(observed), draws))
        return samples

    observed = np.array([[[3.0, 0.0]], [[-2.0, 0.0]]], dtype=np.float32)
    masks = np.array([[[1.0, 0.0]]], dtype=np.float32)
    probabilities = np.array([[0.25, 0.75], [0.75, 0.25]])
    samples, _ = sample_witness(
        proposal,
        observed,
        masks,
        np.zeros(2, dtype=int),
        Partition(),
        probabilities,
        2048,
        17,
        proposal_batch=512,
    )
    assert np.all(samples[:, :, 0, 0] == observed[:, :, 0])
    assert np.allclose((samples[:, :, 0, 1] > 0).mean(1), 0.75, atol=0.04)
