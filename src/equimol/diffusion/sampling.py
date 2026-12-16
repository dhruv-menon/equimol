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

from collections.abc import Sequence
from numbers import Integral
from typing import Callable, Literal

import torch

from equimol.graphs.batch import GraphBatch
from equimol.structure import StructureBatch
from equimol.utils.segment_sum import segment_sum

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
    timesteps: Sequence[int] | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Reverse diffuse from an explicitly supplied CATH backbone state.

    Shapes:
        - x_start and output: [N, 3], in normalized training units.
        - Model timestep: [B], one integer per structure.

    Contract:
        - x_start is the state at start_t, in [0, T).
        - By default, visit every timestep from start_t through 0. A custom
          DDIM grid must be strictly descending, start at start_t, and end at 0.
          DDPM uses the default adjacent grid.
        - Each DDIM update targets the next grid entry as prev_t. After the
          denoiser call at t=0, prev_t=-1 denotes the clean output.
        - Rebuild the graph from structures.with_pos(x_t) each step and use
          model(graph, t) to predict epsilon.
        - Center per structure over present atoms and keep masked slots zero.
        - Draw reverse noise only for DDPM steps above 0, using generator.
          DDIM consumes no RNG. The caller controls the initial corruption.
          The generator keeps its own device, so one seeded on the CPU gives
          the same ensemble whichever device the model runs on.
        - The caller converts the centered output to angstroms using sigma_data.

    The schedule's tail is numerically hostile: with the cosine schedule
    beta[999] is 0.999, so alpha_bar falls 1000-fold in that one step and the
    first update scales x0_hat by sqrt(alpha_bar[998] / alpha_bar[999]) = 31.6.
    In float32 that costs about 50x the reconstruction accuracy of a start one
    step earlier, for no gain: at alpha_bar = 2e-4 the state is still 99.99%
    noise. Prefer the largest start_t whose alpha_bar clears ~1e-4.
    """
    if x_start.shape != structures.pos.shape or not x_start.is_floating_point():
        raise ValueError("x_start must be floating point and match structures.pos shape")
    if x_start.device != structures.pos.device:
        raise ValueError("x_start must be on the same device as structures.pos")
    if sampler not in ("ddpm", "ddim"):
        raise ValueError("sampler must be 'ddpm' or 'ddim'")
    if not isinstance(start_t, Integral) or not 0 <= start_t < len(schedule.alpha_bars):
        raise ValueError("start_t must be within the diffusion schedule")
    if timesteps is not None:
        if sampler != "ddim":
            raise ValueError("Custom timesteps are only supported for DDIM")
        if any(not isinstance(timestep, Integral) for timestep in timesteps):
            raise ValueError("timesteps must contain integers")
        if not timesteps or timesteps[0] != start_t:
            raise ValueError("timesteps must start at start_t")
        if timesteps[-1] != 0:
            raise ValueError("timesteps must end at 0")
        if any(current <= previous for current, previous in zip(timesteps, timesteps[1:])):
            raise ValueError("timesteps must be strictly descending")
    else:
        timesteps = range(start_t, -1, -1)

    # Match x_start's dtype as well as its device: a 0-dim tensor never promotes one with
    # dimensions, so a float64 schedule would otherwise be rounded to float32 mid-expression
    # rather than at a point the caller chose.
    schedule = DiffusionSchedule(
        betas=schedule.betas.to(x_start.device, x_start.dtype),
        alphas=schedule.alphas.to(x_start.device, x_start.dtype),
        alpha_bars=schedule.alpha_bars.to(x_start.device, x_start.dtype),
    )
    batch_index = structures.batch.long()
    num_structures = structures.num_structures
    mask = (
        torch.ones_like(x_start[:, :1], dtype=torch.bool)
        if structures.node_mask is None
        else structures.node_mask[:, None]
    )
    counts = segment_sum(mask.to(x_start.dtype), batch_index, num_structures).clamp_min(1)

    def center_present(values: torch.Tensor) -> torch.Tensor:
        present = torch.where(mask, values, 0)
        means = segment_sum(present, batch_index, num_structures) / counts
        return torch.where(mask, present - means[batch_index], 0)

    x_t = center_present(x_start)
    for timestep, previous_timestep in zip(timesteps, (*timesteps[1:], -1)):
        graph = featurize(structures.with_pos(x_t))
        model_t = torch.full((num_structures,), timestep, dtype=torch.long, device=x_t.device)
        eps_hat = model(graph, model_t)
        if eps_hat.shape != x_t.shape:
            raise ValueError("The denoiser must return predicted noise with the same shape as x_t")
        if sampler == "ddim":
            x_t = _ddim_update(x_t, eps_hat, timestep, previous_timestep, schedule)
        else:
            noise = None
            if timestep > 0:
                # torch.randn requires the generator's device, so draw there and move. A
                # CPU-seeded generator then reproduces an ensemble on any device.
                device = x_t.device if generator is None else generator.device
                noise = torch.randn(
                    x_t.shape, dtype=x_t.dtype, device=device, generator=generator,
                ).to(x_t.device)
            x_t = _ddpm_update(x_t, eps_hat, timestep, schedule, noise)
        x_t = center_present(x_t)

    return x_t


def _ddpm_update(
    x_t: torch.Tensor,
    eps_hat: torch.Tensor,
    timestep: int,
    schedule: DiffusionSchedule,
    noise: torch.Tensor | None,
) -> torch.Tensor:
    """Apply one ancestral update with caller-supplied [N, 3] noise, or None at t=0."""
    beta_t = schedule.betas[timestep]
    alpha_t = schedule.alphas[timestep]
    one_minus_alpha_bar = 1 - schedule.alpha_bars[timestep]
    reverse_mean = alpha_t.rsqrt() * (x_t - beta_t / one_minus_alpha_bar.sqrt() * eps_hat)
    if timestep == 0:
        return reverse_mean
    if noise is None:
        raise ValueError("DDPM requires reverse noise when timestep > 0")

    variance = beta_t * (1 - schedule.alpha_bars[timestep - 1]) / one_minus_alpha_bar
    return reverse_mean + variance.sqrt() * noise


def _ddim_update(
    x_t: torch.Tensor,
    eps_hat: torch.Tensor,
    timestep: int,
    previous_timestep: int,
    schedule: DiffusionSchedule,
) -> torch.Tensor:
    """Apply one deterministic DDIM update, with previous_timestep=-1 for clean output."""
    alpha_bar_t = schedule.alpha_bars[timestep]
    x0_hat = (x_t - (1 - alpha_bar_t).sqrt() * eps_hat) / alpha_bar_t.sqrt()
    if previous_timestep == -1:
        return x0_hat

    alpha_bar_prev = schedule.alpha_bars[previous_timestep]
    return alpha_bar_prev.sqrt() * x0_hat + (1 - alpha_bar_prev).sqrt() * eps_hat
