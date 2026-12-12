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

"""Ensemble metrics for one protein: Cα frames ``[M, N, 3]`` in Å, 
as in the AlphaFlow/Str2Str ATLAS evaluation."""

from __future__ import annotations

import torch

from equimol.geometry.alignment import rmsd, superimpose


def _check_ensemble(ensemble: torch.Tensor, min_frames: int = 2) -> None:
    """Raise ValueError unless ``ensemble`` is a float [M, N, 3] tensor with M >= min_frames."""
    if ensemble.ndim != 3 or ensemble.shape[-1] != 3:
        raise ValueError(f"Expected ensemble with shape [M, N, 3], got {tuple(ensemble.shape)}")
    if not ensemble.is_floating_point():
        raise ValueError(f"Expected a floating point ensemble, got {ensemble.dtype}")
    if ensemble.shape[0] < min_frames:
        raise ValueError(f"Expected at least {min_frames} frames, got {ensemble.shape[0]}")


def pairwise_rmsd(ensemble: torch.Tensor) -> torch.Tensor:
    """Return the mean aligned RMSD over all distinct frame pairs (a scalar measure of spread).

    Uses M^2 alignments, so memory grows as M^2 * N.
    """
    _check_ensemble(ensemble)
    pairwise = rmsd(ensemble[:, None], ensemble[None, :])  # [M, M]
    i, j = torch.triu_indices(len(ensemble), len(ensemble), offset=1, device=ensemble.device)
    return pairwise[i, j].mean()


def rmsf(ensemble: torch.Tensor, reference: torch.Tensor | None = None) -> torch.Tensor:
    """Return the per-residue RMSF [N] after superimposing every frame onto ``reference`` [N, 3].

    ``reference`` defaults to the first frame.
    """
    _check_ensemble(ensemble)
    if reference is None:
        reference = ensemble[0]
    aligned = superimpose(ensemble, reference)
    return (aligned - aligned.mean(dim=0)).square().sum(dim=-1).mean(dim=0).sqrt()


def rmsf_correlation(ensemble: torch.Tensor, reference_ensemble: torch.Tensor, tol: float = 1e-4) -> torch.Tensor:
    """Return the Pearson r between the RMSF profiles of two ensembles of the same protein.

    Frame counts may differ; residue counts must match. Returns nan if either profile is constant
    (standard deviation below ``tol`` Å), since r is undefined there.
    """
    if ensemble.shape[1:] != reference_ensemble.shape[1:]:
        raise ValueError(
            f"Ensembles must have the same residues, got {tuple(ensemble.shape)} and {tuple(reference_ensemble.shape)}"
        )
    a = rmsf(ensemble)
    b = rmsf(reference_ensemble)
    if a.std() < tol or b.std() < tol:
        return torch.tensor(float("nan"), dtype=a.dtype, device=a.device)
    a, b = a - a.mean(), b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm())
