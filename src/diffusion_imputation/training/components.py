"""Shared model construction, atomic checkpoints and fixed-library masks."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from ..models.baselines import NeuralBaseline
from ..models.diffusion import BackboneRegressor, ConditionalDiffusion


def construct(name: str, shape: tuple, config: dict):
    if name == "regressor":
        return BackboneRegressor(*shape, config)
    if name == "diffusion":
        return ConditionalDiffusion(*shape, config)
    if name in {"ae", "vae"}:
        return NeuralBaseline(*shape, variational=name == "vae", hidden=config["baseline_width"])
    raise ValueError(name)


def atomic_checkpoint(path: Path, state: dict):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def training_masks(x: torch.Tensor, library: torch.Tensor, unconditional: float):
    identifiers = torch.randint(len(library), (len(x),), device=x.device)
    mask = library[identifiers].clone()
    empty = torch.rand(len(x), device=x.device) < unconditional
    mask[empty] = 0
    return mask
