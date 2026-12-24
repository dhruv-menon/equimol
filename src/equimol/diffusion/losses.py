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

from __future__ import annotations

import torch
import torch.nn.functional as F


def coordinate_noise_mse(
    eps_hat: torch.Tensor,
    eps: torch.Tensor,
    node_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum squared noise error over coordinates, then average over nodes.

    Shapes:
        - eps_hat, eps: [N, D]
        - node_mask: [N] or [N, 1] or None
    """
    if eps_hat.ndim != 2:
        raise ValueError(
            f"Expected eps_hat with shape [N, D], got {tuple(eps_hat.shape)}"
        )
    if eps.shape != eps_hat.shape:
        raise ValueError(
            f"Expected eps with shape {tuple(eps_hat.shape)}, got {tuple(eps.shape)}"
        )
    if eps.device != eps_hat.device:
        raise ValueError("eps must be on the same device as eps_hat")
    if not torch.is_floating_point(eps_hat):
        raise TypeError(f"eps_hat must be floating point, got {eps_hat.dtype}")
    if not torch.is_floating_point(eps):
        raise TypeError(f"eps must be floating point, got {eps.dtype}")

    per_node_loss = (eps_hat - eps).square().sum(dim=-1)
    if node_mask is None:
        return per_node_loss.mean()

    if node_mask.device != eps_hat.device:
        raise ValueError("node_mask must be on the same device as eps_hat")
    if node_mask.ndim == 2 and node_mask.shape[-1] == 1:
        node_mask = node_mask.squeeze(-1)
    if node_mask.ndim != 1 or node_mask.shape[0] != eps_hat.shape[0]:
        raise ValueError(
            f"Expected node_mask with shape [N] or [N, 1], got {tuple(node_mask.shape)}"
        )

    weights = node_mask.to(dtype=eps_hat.dtype)
    denom = weights.sum()
    if denom <= 0:
        raise ValueError("node_mask must contain at least one valid node")
    return (per_node_loss * weights).sum() / denom


def _backbone_bond_mask(bond_index: torch.Tensor, node_mask: torch.Tensor | None) -> torch.Tensor:
    src, dst = bond_index
    keep = src < dst
    if node_mask is not None:
        keep = keep & node_mask[src] & node_mask[dst]
    return keep


def backbone_bond_loss(
    x0_hat: torch.Tensor,
    x0: torch.Tensor,
    bond_index: torch.Tensor,
    node_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean Smooth L1 error between predicted and reference backbone bond lengths.

    Count each bond once, excluding masked endpoints. An empty selection
    returns a differentiable zero.

    Shapes:
        - x0_hat, x0: [N, 3] in angstroms
        - bond_index: [2, E] long, with both directions of each selected bond
        - node_mask: [N] bool or None
    """
    if x0_hat.ndim != 2 or x0_hat.shape[-1] != 3:
        raise ValueError(f"backbone_bond_loss expects x0_hat with shape [N, 3], got {tuple(x0_hat.shape)}")
    if x0.shape != x0_hat.shape:
        raise ValueError("backbone_bond_loss expects x0 and x0_hat to have the same shape")
    if not x0_hat.is_floating_point() or not x0.is_floating_point():
        raise TypeError("x0 and x0_hat must be floating point")
    if bond_index.ndim != 2 or bond_index.shape[0] != 2:
        raise ValueError(f"backbone_bond_loss expects bond_index with shape [2, E], got {tuple(bond_index.shape)}")
    if bond_index.dtype != torch.long:
        raise TypeError("bond_index must have dtype torch.long")
    if x0.device != x0_hat.device or bond_index.device != x0_hat.device:
        raise ValueError("x0, x0_hat, and bond_index must be on the same device")

    if node_mask is not None:
        if node_mask.shape != (len(x0_hat),) or node_mask.dtype != torch.bool:
            raise ValueError("node_mask must be a boolean tensor with shape [N]")
        if node_mask.device != x0_hat.device:
            raise ValueError("node_mask must be on the same device as x0_hat")
    src, dst = bond_index[:, _backbone_bond_mask(bond_index, node_mask)]
    if not src.numel():
        return x0_hat[:0].sum()

    predicted = torch.linalg.vector_norm(x0_hat[src] - x0_hat[dst], dim=-1)
    reference = torch.linalg.vector_norm(x0[src] - x0[dst], dim=-1)
    return F.smooth_l1_loss(predicted, reference)
