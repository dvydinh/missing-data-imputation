"""Finite-reference sensitivity bounds for a prespecified signal event."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .program import MechanismProgram


@dataclass(frozen=True)
class SignalQuery:
    channel: int
    visible: np.ndarray
    context_cut: float
    event_cut: float
    dataset: str

    @classmethod
    def fit(cls, train, mask, protocol, dataset):
        channel = protocol["channel"]
        visible = mask[channel].astype(bool)
        if not visible.any() or (~visible).sum() < 2:
            raise ValueError("The query channel requires visible entries and two hidden time points.")
        initial = cls(channel, visible, 0.0, 0.0, dataset)
        return cls(
            channel,
            visible,
            float(np.quantile(initial.context_value(train), protocol["context_quantile"])),
            float(np.quantile(initial.event_value(train), protocol["event_quantile"])),
            dataset,
        )

    def context_value(self, records):
        return records[..., self.channel, :][..., self.visible].mean(-1)

    def event_value(self, records):
        hidden = records[..., self.channel, :][..., ~self.visible]
        if self.dataset == "gas":
            return np.abs(hidden[..., -1] - hidden[..., 0])
        return np.ptp(hidden, axis=-1)

    def context(self, records):
        return self.context_value(records) >= self.context_cut

    def event(self, records):
        return self.event_value(records) > self.event_cut


def coefficient(values, labels, program, mask_id):
    result = np.zeros((program.cells, program.masks))
    result[:, mask_id] = np.bincount(labels, weights=values, minlength=program.cells) / len(labels)
    return result


def with_rows(base, matrix, target, radius):
    return MechanismProgram(
        np.asarray(matrix),
        np.asarray(target),
        np.asarray(radius),
        base.cells,
        base.masks,
        base.lower,
        base.upper,
    )


def box_only(base):
    # A zero row keeps the solver's feasibility diagnostics defined.
    return with_rows(base, np.zeros_like(base.matrix[:1]), [0.0], [0.0])


def add_moment(base, coefficient_row, observed_moment, tolerance):
    return with_rows(
        base,
        np.vstack([base.matrix, coefficient_row.ravel()]),
        np.append(base.target, observed_moment),
        np.append(base.radius, tolerance),
    )


def paired_endpoint_check(truth_event, generated_rate, weights, groups, repetitions, seed):
    """Compare the imputed and complete events under the same witness context law."""
    weighted = np.column_stack([weights * truth_event, weights * generated_rate, weights])
    unique, inverse = np.unique(groups, return_inverse=True)
    grouped = np.zeros((len(unique), 3))
    np.add.at(grouped, inverse, weighted)
    total = grouped.sum(axis=0)
    if total[2] <= 0:
        raise ValueError("Zero held-out witness context mass")
    real, generated = total[:2] / total[2]
    interval = None
    if len(unique) > 1:
        rng = np.random.default_rng(seed)
        boot = grouped[rng.integers(len(unique), size=(repetitions, len(unique)))].sum(axis=1)
        interval = np.quantile((boot[:, 1] - boot[:, 0]) / boot[:, 2], [0.025, 0.975]).tolist()
    return {
        "records": len(groups),
        "groups": len(unique),
        "reference_frequency": float(real),
        "generated_frequency": float(generated),
        "paired_difference": float(generated - real),
        "group_bootstrap95": interval,
    }
