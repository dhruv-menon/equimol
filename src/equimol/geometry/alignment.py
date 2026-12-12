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

"""Rigid superposition (Kabsch) and RMSD, batched over leading dimensions ``[..., N, 3]``."""

from __future__ import annotations

import torch


def kabsch(mobile: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the proper rotation [..., 3, 3] and translation [..., 3] fitting ``mobile`` onto ``target``.

    ``mobile @ rotation.mT + translation[..., None, :]`` is the least-RMSD fit. Leading dimensions
    broadcast. Gradients through the SVD are unstable for degenerate (e.g. identical) frames.
    """
    if mobile.shape[-1] != 3 or target.shape[-1] != 3:
        raise ValueError(f"kabsch expects [..., N, 3] inputs, got {tuple(mobile.shape)} and {tuple(target.shape)}")
    if mobile.shape[-2] != target.shape[-2]:
        raise ValueError(f"kabsch needs the same N atoms, got {mobile.shape[-2]} and {target.shape[-2]}")
    if mobile.shape[-2] < 3:
        raise ValueError(f"kabsch needs at least 3 atoms, got {mobile.shape[-2]}")

    mobile_mean = mobile.mean(dim=-2, keepdim=True)
    target_mean = target.mean(dim=-2, keepdim=True)
    covariance = (mobile - mobile_mean).mT @ (target - target_mean)

    U, _, Vh = torch.linalg.svd(covariance)
    ones = torch.ones_like(covariance[..., 0, 0])
    signs = torch.where(torch.linalg.det(U @ Vh) < 0, -ones, ones)  # avoid reflections
    D = torch.diag_embed(torch.stack([ones, ones, signs], dim=-1))

    rotation = (U @ D @ Vh).mT
    translation = (target_mean - mobile_mean @ rotation.mT).squeeze(-2)
    return rotation, translation


def superimpose(mobile: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return ``mobile`` [..., N, 3] rigidly moved onto ``target``."""
    rotation, translation = kabsch(mobile, target)
    return mobile @ rotation.mT + translation[..., None, :]


def rmsd(a: torch.Tensor, b: torch.Tensor, align: bool = True) -> torch.Tensor:
    """Return the RMSD [...] between frames ``a`` and ``b`` [..., N, 3], superimposing ``a`` first if ``align``."""
    if align:
        a = superimpose(a, b)
    elif a.shape[-1] != 3 or b.shape[-1] != 3 or a.shape[-2] != b.shape[-2]:
        raise ValueError(f"rmsd expects matching [..., N, 3] inputs, got {tuple(a.shape)} and {tuple(b.shape)}")
    return (a - b).square().sum(dim=-1).mean(dim=-1).sqrt()
