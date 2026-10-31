from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize


class ZeroProbabilityContextError(ValueError):
    """The conditional query is undefined for a feasible mechanism."""


@dataclass
class MechanismProgram:
    matrix: np.ndarray
    target: np.ndarray
    radius: np.ndarray
    cells: int
    masks: int
    lower: float
    upper: float

    def __post_init__(self):
        variables = self.cells * self.masks
        if self.matrix.shape != (len(self.target), variables) or self.radius.shape != self.target.shape:
            raise ValueError("Incompatible moment dimensions")
        if not np.isfinite(self.matrix).all() or not np.isfinite(self.target).all():
            raise ValueError("Non-finite moment program")
        if np.any(self.radius < 0) or not 0 <= self.lower <= self.upper <= 1:
            raise ValueError("Invalid uncertainty or probability bounds")
        self.equality = np.kron(np.eye(self.cells), np.ones((1, self.masks)))
        self.inequality = np.concatenate([self.matrix, -self.matrix])
        self.bound = np.concatenate([self.target + self.radius, -self.target + self.radius])

    def violation(self, probabilities: np.ndarray) -> float:
        flat = np.asarray(probabilities).reshape(-1)
        return float(
            max(
                np.max(np.abs(self.equality @ flat - 1)),
                np.max(self.inequality @ flat - self.bound),
                np.max(self.lower - flat),
                np.max(flat - self.upper),
                0,
            )
        )

    def solve(self, objective: np.ndarray, maximize: bool = False):
        coefficient = np.asarray(objective, dtype=float).reshape(-1)
        result = linprog(
            -coefficient if maximize else coefficient,
            A_ub=self.inequality,
            b_ub=self.bound,
            A_eq=self.equality,
            b_eq=np.ones(self.cells),
            bounds=(self.lower, self.upper),
            method="highs",
        )
        if not result.success:
            raise RuntimeError(f"Mechanism program failed: {result.message}")
        probabilities = result.x.reshape(self.cells, self.masks)
        if self.violation(probabilities) > 1e-6:
            raise RuntimeError("The LP returned an infeasible witness.")
        return probabilities, float(coefficient @ result.x)

    def center(self):
        nominal = np.full(self.cells * self.masks, 1 / self.masks)
        if self.violation(nominal) <= 1e-10:
            return nominal.reshape(self.cells, self.masks)
        initial, _ = self.solve(np.zeros(self.cells * self.masks))
        result = minimize(
            lambda x: 0.5 * np.square(x - nominal).sum(),
            initial.ravel(),
            jac=lambda x: x - nominal,
            method="SLSQP",
            bounds=Bounds(self.lower, self.upper),
            constraints=[
                LinearConstraint(self.matrix, self.target - self.radius, self.target + self.radius),
                LinearConstraint(self.equality, 1, 1),
            ],
            options={"maxiter": 1000, "ftol": 1e-10},
        )
        if not result.success or self.violation(result.x) > 1e-6:
            raise RuntimeError("The declared minimum-distance center did not converge feasibly.")
        return result.x.reshape(self.cells, self.masks)

    def point_fit(self, ridge: float = 1e-4):
        nominal = np.full(self.cells * self.masks, 1 / self.masks)
        if self.lower == self.upper:
            return nominal.reshape(self.cells, self.masks)
        weights = 1 / np.maximum(self.radius, 1e-4)

        def objective(x):
            residual = (self.matrix @ x - self.target) * weights
            return 0.5 * residual @ residual + 0.5 * ridge * np.square(x - nominal).sum()

        def gradient(x):
            return self.matrix.T @ ((self.matrix @ x - self.target) * weights**2) + ridge * (x - nominal)

        result = minimize(
            objective,
            nominal,
            jac=gradient,
            method="SLSQP",
            bounds=Bounds(self.lower, self.upper),
            constraints=[LinearConstraint(self.equality, 1, 1)],
            options={"maxiter": 1000, "ftol": 1e-10},
        )
        if not result.success:
            raise RuntimeError("Single-mechanism moment estimator failed to converge")
        return result.x.reshape(self.cells, self.masks)

    def fractional_bound(self, numerator: np.ndarray, denominator: np.ndarray, maximize: bool):
        """Charnes-Cooper transform; denominator is optimized with the same mechanism."""
        a, d = np.asarray(numerator).ravel(), np.asarray(denominator).ravel()
        variables = self.cells * self.masks
        if np.any(d < 0) or len(a) != variables or len(d) != variables:
            raise ValueError("Invalid fractional objective")
        _, minimum_denominator = self.solve(d)
        if minimum_denominator <= 1e-10:
            raise ZeroProbabilityContextError(
                "The compatible set permits a zero-probability conditioning event."
            )
        inequality = np.column_stack([self.inequality, -self.bound])
        lower_bound = np.column_stack([-np.eye(variables), np.full(variables, self.lower)])
        upper_bound = np.column_stack([np.eye(variables), np.full(variables, -self.upper)])
        equality = np.vstack(
            [
                np.column_stack([self.equality, -np.ones(self.cells)]),
                np.r_[d, 0][None],
            ]
        )
        result = linprog(
            np.r_[-a if maximize else a, 0],
            A_ub=np.vstack([inequality, lower_bound, upper_bound]),
            b_ub=np.zeros(len(inequality) + 2 * variables),
            A_eq=equality,
            b_eq=np.r_[np.zeros(self.cells), 1],
            bounds=[(0, None)] * (variables + 1),
            method="highs",
        )
        if not result.success or result.x[-1] <= 0:
            raise RuntimeError(f"Fractional mechanism program failed: {result.message}")
        flat = result.x[:-1] / result.x[-1]
        if self.violation(flat) > 1e-6:
            raise RuntimeError("The conditional-bound witness is infeasible.")
        value = float(a @ flat / (d @ flat))
        return flat.reshape(self.cells, self.masks), value

    def identification_residual(self, numerator, denominator, reference):
        """Test the equality system at an interior feasible mechanism."""
        flat = np.asarray(reference, dtype=float).ravel()
        numerator = np.asarray(numerator, dtype=float).ravel()
        denominator = np.asarray(denominator, dtype=float).ravel()
        if self.violation(flat) > 1e-8 or np.any(self.radius):
            raise ValueError("A feasible witness for an exact equality system is required")
        if np.any(flat <= self.lower + 1e-8) or np.any(flat >= self.upper - 1e-8):
            raise ValueError("The reference must lie strictly inside the probability bounds")
        if denominator @ flat <= 0:
            raise ValueError("The reference has zero conditioning mass")
        equalities = np.vstack([self.equality, self.matrix])
        value = (numerator @ flat) / (denominator @ flat)
        contrast = numerator - value * denominator
        coefficients = np.linalg.lstsq(equalities.T, contrast, rcond=None)[0]
        return float(value), contrast - equalities.T @ coefficients


def fit_program(
    prior: np.ndarray,
    cell_ids: np.ndarray,
    observed: np.ndarray,
    mask_ids: np.ndarray,
    features,
    cells: int,
    alpha: float,
    gamma: float,
    prior_radius: float = 0.0,
    effective_units: float | None = None,
):
    count = len(features.masks)
    width = features.weights.shape[-1] + 2
    matrix = np.zeros((count * width, cells * count))
    target = np.zeros(count * width)
    for mask in range(count):
        phi = features.transform(prior, mask)
        for cell in range(cells):
            matrix[mask * width : (mask + 1) * width, cell * count + mask] = (
                phi * (cell_ids == cell)[:, None]
            ).mean(0)
        selected = mask_ids == mask
        if selected.any():
            target[mask * width : (mask + 1) * width] = features.transform(observed[selected], mask).sum(
                0
            ) / len(observed)
    units = effective_units if effective_units is not None else len(observed)
    if not 1 <= units <= len(observed) + 1e-8:
        raise ValueError("Invalid effective calibration-unit count")
    radius = np.full_like(target, np.sqrt(2 * np.log(2 * len(target) / alpha) / units) + prior_radius)
    return MechanismProgram(
        matrix, target, radius, cells, count, 1 / (gamma * count), min(1.0, gamma / count)
    )


def uniform_prior_radius(
    cells: int, moments: int, draws: int, upper: float, alpha: float, nonnegative: bool = False
):
    log_cardinality = cells * np.log(2) + np.log(2 * moments / alpha)
    multiplier = 0.5 if nonnegative else 2.0
    return float(upper * np.sqrt(multiplier * log_cardinality / draws))
