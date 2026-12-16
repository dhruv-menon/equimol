# --------------------------------------------------------
#  █▀▀▀▀ ▄▀▀▀▄ █   █ ▀█▀ █▄ ▄█ ▄▀▀▀▄ █
#  █▀▀▀  █ ▀▄▀ █   █  █  █ ▀ █ █   █ █
#  ▀▀▀▀▀  ▀▀ ▀  ▀▀▀  ▀▀▀ ▀   ▀  ▀▀▀  ▀▀▀▀▀
#
# equimol: equivariant graph neural networks for molecules and proteins
# Author: Dhruv Menon
#
# Apache License 2.0. See LICENSE in the repo root.
# Copyright (c) 2026 Dhruv Menon
# --------------------------------------------------------

"""Reverse coordinate diffusion for the CATH backbone denoiser."""

from __future__ import annotations

from typing import Callable, Literal

import torch

from equimol.graphs.batch import GraphBatch
from equimol.structure import StructureBatch

from .schedules import DiffusionSchedule


@torch.no_grad()
def sample_backbone_coordinates(
    model: Callable[[GraphBatch, torch.Tensor], torch.Tensor],
    featurize: Callable[[StructureBatch], GraphBatch],
    structures: StructureBatch,
    x_start: torch.Tensor,
    schedule: DiffusionSchedule,
    *,
    start_t: int,
    sampler: Literal["ddpm", "ddim"],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Reverse diffuse from an explicitly supplied CATH backbone state.

    Shapes:
        - x_start and output: [N, 3], in normalized training units.
        - Model timestep: [B], one integer per structure.

    Contract:
        - x_start is the state at start_t, in [0, T). Visit start_t through 0.
        - Rebuild the graph from structures.with_pos(x_t) each step and use
          model(graph, t) to predict epsilon.
        - Center per structure over present atoms and keep masked slots zero.
        - Draw reverse noise only for DDPM steps above 0, using generator.
          DDIM consumes no RNG. The caller controls the initial corruption.
        - The caller converts the centered output to angstroms using sigma_data.
    """
    raise NotImplementedError("Implement the shared backbone sampling loop")


def _ddpm_update(
    x_t: torch.Tensor,
    eps_hat: torch.Tensor,
    timestep: int,
    schedule: DiffusionSchedule,
    noise: torch.Tensor | None,
) -> torch.Tensor:
    """Apply one ancestral update with caller-supplied [N, 3] noise, or None at t=0."""
    raise NotImplementedError("Implement the ancestral DDPM update")


def _ddim_update(
    x_t: torch.Tensor,
    eps_hat: torch.Tensor,
    timestep: int,
    schedule: DiffusionSchedule,
) -> torch.Tensor:
    """Apply one deterministic DDIM update with eta=0 and alpha_bar_prev=1 at t=0."""
    raise NotImplementedError("Implement the deterministic DDIM update")
