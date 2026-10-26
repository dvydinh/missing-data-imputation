from __future__ import annotations

import numpy as np


def sample_witness(
    base_sampler,
    observed: np.ndarray,
    masks: np.ndarray,
    mask_ids: np.ndarray,
    partition,
    probabilities: np.ndarray,
    draws: int,
    seed: int,
    proposal_batch: int = 32,
    max_rounds: int = 1024,
):
    if np.any(probabilities < -1e-8) or not np.allclose(probabilities.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid global witness mechanism")
    rng = np.random.default_rng(seed)
    output = np.empty((len(observed), draws, *observed.shape[1:]), dtype=np.float32)
    totals = np.zeros(len(observed), dtype=np.int64)
    for begin in range(0, len(observed), 4):
        selected = np.arange(begin, min(begin + 4, len(observed)))
        accepted = {int(index): [] for index in selected}
        for _ in range(max_rounds):
            active = np.asarray([index for index in selected if len(accepted[int(index)]) < draws])
            if not len(active):
                break
            identifiers = mask_ids[active]
            visible_masks = masks[identifiers]
            ceilings = probabilities[:, identifiers].max(0)
            if np.any(ceilings <= 0):
                raise ValueError("Witness assigns zero probability to an observed mask")
            candidates = base_sampler(observed[active], visible_masks, proposal_batch)
            visible = np.broadcast_to(visible_masks[:, None].astype(bool), candidates.shape)
            reference = np.broadcast_to(observed[active, None], candidates.shape)
            if not np.array_equal(candidates[visible], reference[visible]):
                raise ValueError("The conditional sampler changed an observed value")
            cells = partition.predict(candidates.reshape(-1, *observed.shape[1:])).reshape(
                len(active), proposal_batch
            )
            probability = probabilities[cells, identifiers[:, None]] / ceilings[:, None]
            keep = rng.random(probability.shape) < probability
            for offset, index in enumerate(active):
                accepted[int(index)].extend(candidates[offset, keep[offset]])
                totals[index] += proposal_batch
        for index in selected:
            if len(accepted[int(index)]) < draws:
                raise RuntimeError("Rejection sampler exhausted its explicit proposal budget")
            output[index] = np.asarray(accepted[int(index)][:draws])
    return output, {
        "proposals_per_record": totals.tolist(),
        "sampler": "joint_rejection",
        "exactness_scope": "exact only relative to the supplied conditional base law",
    }
