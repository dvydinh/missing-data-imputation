from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class ControlledOracle:
    """Known conditional law of the explicitly simulated complete-data population."""

    def __init__(
        self, distribution: str, mean: np.ndarray, scale: np.ndarray, shape: tuple, seed: int, time_rho=0.0
    ):
        self.kind, self.shape, self.rng = distribution, shape, np.random.default_rng(seed)
        channels, length = shape
        center = np.broadcast_to(mean[0], shape).ravel()
        scaling = np.broadcast_to(scale[0], shape).ravel()
        self.location = -center / scaling
        if not -1 < time_rho < 1:
            raise ValueError("AR(1) requires an absolute correlation below one.")
        times = np.arange(length)
        temporal = time_rho ** np.abs(times[:, None] - times[None, :])
        covariance = np.kron(0.7 * np.ones((channels, channels)) + 0.3 * np.eye(channels), temporal)
        self.covariance = covariance / np.outer(scaling, scaling)
        offset = np.broadcast_to(np.linspace(-1, 1, channels)[:, None], shape).ravel() / scaling
        self.locations = np.stack([self.location - offset, self.location + offset])
        self.cache = {}

    def conditional_parts(self, mask):
        key = mask.tobytes()
        if key not in self.cache:
            observed = np.flatnonzero(mask.ravel())
            missing = np.flatnonzero(~mask.astype(bool).ravel())
            coo = self.covariance[np.ix_(observed, observed)]
            cmo = self.covariance[np.ix_(missing, observed)]
            gain = np.linalg.solve(coo, cmo.T).T if len(observed) else np.zeros((len(missing), 0))
            residual = self.covariance[np.ix_(missing, missing)] - gain @ cmo.T
            factor = np.linalg.cholesky((residual + residual.T) / 2)
            logdet = np.linalg.slogdet(coo)[1] if len(observed) else 0.0
            if len(self.cache) >= 32:
                del self.cache[next(iter(self.cache))]
            self.cache[key] = observed, missing, coo, gain, factor, logdet
        return self.cache[key]

    def sample(self, values: np.ndarray, masks: np.ndarray, draws: int):
        result = np.repeat(values[:, None], draws, axis=1).astype(np.float32)
        for index, mask in enumerate(masks):
            observed, missing, coo, gain, factor, logdet = self.conditional_parts(mask)
            if not len(missing):
                continue
            y = values[index].ravel()[observed]
            if self.kind == "mixture":
                differences = y[None] - self.locations[:, observed]
                quadratic = np.array(
                    [d @ np.linalg.solve(coo, d) if len(observed) else 0.0 for d in differences]
                )
                logits = -0.5 * (quadratic + logdet)
                probabilities = np.exp(logits - logsumexp(logits))
                components = self.rng.choice(2, size=draws, p=probabilities)
                locations = self.locations[components]
                means = locations[:, missing] + (y[None] - locations[:, observed]) @ gain.T
                completed = means + self.rng.normal(size=(draws, len(missing))) @ factor.T
            else:
                difference = y - self.location[observed]
                conditional_mean = self.location[missing] + gain @ difference
                noise = self.rng.normal(size=(draws, len(missing))) @ factor.T
                if self.kind == "student_t":
                    quadratic = difference @ np.linalg.solve(coo, difference) if len(observed) else 0.0
                    degrees = 5 + len(observed)
                    noise *= np.sqrt((5 + quadratic) / degrees)
                    noise /= np.sqrt(self.rng.chisquare(degrees, size=(draws, 1)) / degrees)
                elif self.kind != "gaussian":
                    raise ValueError("Unknown oracle population")
                completed = conditional_mean + noise
            flat = result[index].reshape(draws, -1)
            flat[:, missing] = completed
        return result
