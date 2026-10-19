from __future__ import annotations

import numpy as np
import torch
from sklearn.impute import KNNImputer
from torch import nn


class NeuralBaseline(nn.Module):
    def __init__(self, channels: int, length: int, variational: bool, hidden: int = 512, latent: int = 64):
        super().__init__()
        self.shape, self.variational, self.latent = (channels, length), variational, latent
        dimension = channels * length
        self.context = nn.Sequential(
            nn.Linear(2 * dimension, hidden), nn.SiLU(), nn.Linear(hidden, 2 * latent)
        )
        self.posterior = (
            nn.Sequential(nn.Linear(3 * dimension, hidden), nn.SiLU(), nn.Linear(hidden, 2 * latent))
            if variational
            else None
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent + 2 * dimension, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dimension * (2 if variational else 1)),
        )

    def encode(self, x, mask):
        context = torch.cat([(x * mask).flatten(1), mask.flatten(1)], -1)
        mean, logvar = self.context(context).chunk(2, -1)
        return context, mean, logvar.clamp(-8, 6)

    def decode(self, z, context):
        output = self.decoder(torch.cat([z, context], -1))
        if self.variational:
            mean, logscale = output.chunk(2, -1)
            return mean, logscale.clamp(-6, 3)
        return output, None

    def loss(self, x, mask):
        context, prior_mean, prior_logvar = self.encode(x, mask)
        active = (1 - mask).flatten(1)
        if self.variational:
            mean, logvar = self.posterior(torch.cat([context, x.flatten(1)], -1)).chunk(2, -1)
            logvar = logvar.clamp(-8, 6)
            z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
            prediction, logscale = self.decode(z, context)
            nll = (logscale + 0.5 * (prediction - x.flatten(1)).square() * torch.exp(-2 * logscale)) * active
            kl = (
                0.5
                * (
                    prior_logvar
                    - logvar
                    + (logvar.exp() + (mean - prior_mean).square()) / prior_logvar.exp()
                    - 1
                ).sum()
            )
            return (nll.sum() + kl) / active.sum().clamp_min(1)
        prediction, _ = self.decode(prior_mean, context)
        return ((prediction - x.flatten(1)).square() * active).sum() / active.sum().clamp_min(1)

    @torch.no_grad()
    def sample(self, observed, mask, draws: int):
        outputs = []
        context, mean, logvar = self.encode(observed, mask)
        for _ in range(draws if self.variational else 1):
            z = mean + (0.5 * logvar).exp() * torch.randn_like(mean) if self.variational else mean
            prediction, logscale = self.decode(z, context)
            if logscale is not None:
                prediction += logscale.exp() * torch.randn_like(prediction)
            prediction = prediction.reshape(len(observed), *self.shape)
            outputs.append(mask * observed + (1 - mask) * prediction)
        return torch.stack(outputs, 1)


def classical_samples(name: str, train: np.ndarray, observed: np.ndarray, mask: np.ndarray):
    output = observed.copy()
    if name == "mean":
        output = np.where(mask, observed, train.mean(axis=(0, 2), keepdims=True))
    elif name == "knn":
        size = min(len(train), 2000)
        boundaries = np.linspace(0, len(train), size + 1, dtype=int)
        indices = np.random.default_rng(2026).integers(boundaries[:-1], boundaries[1:])
        reference = train[indices].reshape(size, -1)
        model = KNNImputer(n_neighbors=min(10, len(reference)), keep_empty_features=True).fit(reference)
        query = np.where(mask, observed, np.nan).reshape(len(observed), -1)
        output = model.transform(query).reshape(observed.shape)
    elif name == "interpolation":
        for row in range(len(observed)):
            for channel in range(observed.shape[1]):
                indices = np.flatnonzero(mask[row, channel])
                output[row, channel] = (
                    np.interp(np.arange(observed.shape[-1]), indices, observed[row, channel, indices])
                    if len(indices)
                    else train[:, channel].mean()
                )
    else:
        raise ValueError(name)
    return np.where(mask, observed, output).astype(np.float32)[:, None]


def channel_covariance(train):
    """Same-instant covariance for complete records normalised on the training split."""
    cross = np.zeros((train.shape[1], train.shape[1]))
    totals = np.zeros(train.shape[1])
    count = len(train) * train.shape[-1]
    for start in range(0, len(train), 256):
        batch = train[start : start + 256].astype(float)
        totals += batch.sum((0, 2))
        cross += (batch @ batch.transpose(0, 2, 1)).sum(0)
    return (cross - np.outer(totals, totals) / count) / (count - 1)


def ccr_samples(covariance, observed, mask, interpolation):
    """Group instants by their visible channels. Only empty instants use interpolation."""
    channels = mask.shape[1]
    if channels > 62:
        raise ValueError("Channel bit masks support up to 62 channels")
    m = mask.transpose(0, 2, 1).reshape(-1, channels).astype(bool)
    x = observed.transpose(0, 2, 1).reshape(-1, channels)
    result = interpolation[:, 0].transpose(0, 2, 1).reshape(-1, channels).copy()
    keys = m @ (1 << np.arange(channels))
    order = keys.argsort()
    for rows in np.split(order, np.flatnonzero(np.diff(keys[order])) + 1):
        visible = m[rows[0]]
        if visible.any() and not visible.all():
            gain = covariance[np.ix_(~visible, visible)] @ np.linalg.pinv(
                covariance[np.ix_(visible, visible)], hermitian=True
            )
            result[np.ix_(rows, ~visible)] = x[np.ix_(rows, visible)] @ gain.T
    output = np.where(m, x, result).reshape(len(mask), mask.shape[2], channels)
    return output.transpose(0, 2, 1)[:, None].astype(np.float32)


def complete_knn(train, observed, mask):
    """Same 2,000 complete donors and ten neighbours as the original KNN imputer."""
    size = min(len(train), 2000)
    boundaries = np.linspace(0, len(train), size + 1, dtype=int)
    indices = np.random.default_rng(2026).integers(boundaries[:-1], boundaries[1:])
    bank = train[indices].reshape(size, -1).astype(float)
    visible = mask.reshape(len(mask), -1).astype(float)
    values = observed.reshape(len(mask), -1) * visible
    # Query-only terms and the nan-Euclidean rescaling are constant across complete donors.
    distance = visible @ (bank**2).T - 2 * (values @ bank.T)
    k = min(10, size)
    neighbors = np.argpartition(distance, k - 1, axis=1)[:, :k]
    estimate = bank[neighbors].mean(axis=1).reshape(mask.shape)
    return np.where(mask, observed, estimate).astype(np.float32)[:, None]


def lead_residuals(train, mean, scale, tolerance):
    labels = ("III", "aVR", "aVL", "aVF")
    squared = np.zeros(4)
    for start in range(0, len(train), 256):
        native = train[start : start + 256, :6].astype(float) * scale[:, :6] + mean[:, :6]
        i, ii = native[:, 0], native[:, 1]
        predicted = np.stack([ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2], axis=1)
        squared += np.square(native[:, 2:6] - predicted).sum((0, 2))
    ratios = np.sqrt(squared / (len(train) * train.shape[-1])) / scale[0, 2:6, 0]
    return {
        "relative_rmse": dict(zip(labels, ratios.tolist())),
        "tolerance": tolerance,
        "mark_determined": bool(np.all(ratios <= tolerance)),
    }
