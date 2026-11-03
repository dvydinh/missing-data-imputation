from __future__ import annotations

import numpy as np

from ..common import write_json
from ..identification.program import MechanismProgram


def finite_reference_check():
    atoms = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    matrix = np.zeros((4, 8))
    matrix[0, ::2] = 0.25
    matrix[1, [4, 6]] = 0.25
    matrix[2, 1::2] = 0.25
    matrix[3, [3, 7]] = 0.25
    target = np.array([0.5, 0.25, 0.5, 0.25])
    program = MechanismProgram(matrix, target, np.zeros(4), 4, 2, 0.25, 0.75)
    numerator, denominator = np.zeros(8), np.zeros(8)
    numerator[6], denominator[[4, 6]] = 0.25, 0.25
    lower, lo = program.fractional_bound(numerator, denominator, False)
    upper, hi = program.fractional_bound(numerator, denominator, True)
    center = program.center()
    center_value, residual = program.identification_residual(numerator, denominator, center)
    fixed_value, fixed_residual = program.identification_residual(denominator, denominator, center)
    if not np.isclose(center_value, 0.5) or np.linalg.norm(residual) <= 1e-8:
        raise AssertionError("The ambiguous query should have an unidentified direction")
    if not np.isclose(fixed_value, 1.0) or np.linalg.norm(fixed_residual) > 1e-8:
        raise AssertionError("A constant query should have zero residual")
    if not np.allclose([lo, hi], [0.25, 0.75], atol=1e-7):
        raise AssertionError("Fractional bounds disagree with the analytic two-world result")
    for sign in (-1, 1):
        probability = 0.5 + sign * 0.25 * atoms[:, 0] * atoms[:, 1]
        witness = np.column_stack([probability, 1 - probability])
        if not np.allclose(matrix @ witness.ravel(), target, atol=1e-10):
            raise AssertionError("The two mechanisms do not reproduce the same observations")
    return {
        "lower": lo,
        "upper": hi,
        "center": center.tolist(),
        "ambiguous_query_residual_norm": float(np.linalg.norm(residual)),
        "constant_query_residual_norm": float(np.linalg.norm(fixed_residual)),
        "lower_violation": program.violation(lower),
        "upper_violation": program.violation(upper),
        "scope": "exact four-atom reference; not a trained diffusion result",
    }


def continuous_reference_check():
    from scipy.integrate import quad
    from scipy.stats import norm

    delta, observed = 0.4, 1.0
    odd, _ = quad(lambda z: np.tanh(z) * norm.pdf(z), -np.inf, np.inf)
    moment, _ = quad(lambda z: z * np.tanh(z) * norm.pdf(z), -np.inf, np.inf)
    conditional_mean = 2 * delta * np.tanh(observed) * moment
    if abs(odd) > 1e-10 or conditional_mean <= 0:
        raise AssertionError("Continuous non-identifiability witness failed")
    return {
        "opposite_conditional_means": [-conditional_mean, conditional_mean],
        "observed_law_difference": 2 * delta * np.tanh(observed) * odd,
        "scope": "analytic Gaussian prior and two selection mechanisms",
    }


def run_checks(run):
    results = {
        "finite_reference": finite_reference_check(),
        "continuous_reference": continuous_reference_check(),
    }
    write_json(run / "mathematical_checks.json", results)
    return results
