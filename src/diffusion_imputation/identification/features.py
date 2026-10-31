from __future__ import annotations

import numpy as np
from sklearn.cluster import MiniBatchKMeans


class Partition:
    def __init__(self, centers: np.ndarray, projection: np.ndarray):
        self.centers = centers
        self.projection = projection

    @classmethod
    def fit(cls, complete: np.ndarray, cells: int, width: int, seed: int):
        if cells > len(complete):
            raise ValueError("More partition cells than complete training records")
        rng = np.random.default_rng(seed)
        dimension = int(np.prod(complete.shape[1:]))
        projection = rng.normal(size=(dimension, width)) / np.sqrt(dimension)
        embedded = np.tanh(complete.reshape(len(complete), -1) @ projection)
        estimator = MiniBatchKMeans(
            n_clusters=cells, batch_size=min(2048, len(complete)), random_state=seed, n_init=5
        )
        estimator.fit(embedded)
        return cls(estimator.cluster_centers_, projection)

    def predict(self, complete: np.ndarray) -> np.ndarray:
        embedded = np.tanh(complete.reshape(len(complete), -1) @ self.projection)
        distances = ((embedded[:, None] - self.centers[None]) ** 2).sum(-1)
        return distances.argmin(1)

    def save(self, path):
        np.savez_compressed(path, centers=self.centers, projection=self.projection)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as values:
            return cls(values["centers"], values["projection"])


class ObservableFeatures:
    def __init__(self, masks: np.ndarray, weights: np.ndarray, offsets: np.ndarray):
        self.masks, self.weights, self.offsets = masks, weights, offsets

    @classmethod
    def create(cls, masks: np.ndarray, width: int, seed: int):
        rng = np.random.default_rng(seed)
        dimension = int(np.prod(masks.shape[1:]))
        weights = rng.normal(size=(len(masks), dimension, width)) / np.sqrt(dimension)
        offsets = rng.uniform(0, 2 * np.pi, size=(len(masks), width))
        return cls(masks, weights, offsets)

    def transform(self, x: np.ndarray, mask_id: int) -> np.ndarray:
        visible = (x * self.masks[mask_id]).reshape(len(x), -1)
        features = np.cos(visible @ self.weights[mask_id] + self.offsets[mask_id])
        context_positive = visible.sum(1) > 0
        return np.column_stack([np.ones(len(x)), features, context_positive])

    def save(self, path):
        np.savez_compressed(path, masks=self.masks, weights=self.weights, offsets=self.offsets)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as values:
            return cls(values["masks"], values["weights"], values["offsets"])
