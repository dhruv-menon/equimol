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

# Rigid-motion helpers for equivariance tests (moving to the equivariance-testing library)

from __future__ import annotations
import torch

def translate(x: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Translate coordinates
    Args: - x: Coordinate tensor with shape [N, D]
          - shift: Translation vector with shape [D]
    Returns:
        Tensor with shape [N, D]"""

    return x + shift.to(device = x.device, dtype = x.dtype)


def rotate(x: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Rotate row-vector coordinates by an orthogonal matrix.

    Args: - x: Coordinate tensor with shape [N, D]
          - rotation: Orthogonal matrix with shape [D, D]

    Returns:
        Tensor with shape [N, D]"""
    # x @ rotation.T
    return x @ rotation.to(device = x.device, dtype = x.dtype).T


def random_rotation(dim: int = 3, *, device = None, dtype = None) -> torch.Tensor:
    """Sample a random rotation/reflection matrix with shape [D, D]

    QR gives an orthogonal matrix. For equivariance tests, allowing determinant
    -1 is fine because EGNNs are E(n)-equivariant, not only SO(n)-equivariant"""

    q, _ = torch.linalg.qr(torch.randn(dim, dim, device = device, dtype = dtype))
    return q
