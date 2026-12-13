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

"""Ensemble metrics for one protein: Cα frames ``[M, N, 3]`` in Å, as in the AlphaFlow/Str2Str ATLAS evaluation.

See docs/evaluation-protocol.md for the conventions these follow.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from ot.gaussian import bures_wasserstein_distance

from equimol.geometry.alignment import rmsd, superimpose

PCAW2FIT = Literal["reference", "joint"]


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


def pca_projection(
    ensemble: torch.Tensor,
    basis_ensemble: torch.Tensor,
    num_components: int = 2,
) -> torch.Tensor:
    """Project ``ensemble`` onto the first principal components of ``basis_ensemble``.

    Shapes:
        - ensemble: [M, N, 3]; basis_ensemble: [K, N, 3] with the same N; output: [M, num_components]

    Contract:
        - Both are flattened to [frames, 3N]. The basis is centred on its own mean, and that
          same mean is subtracted from ``ensemble``, so the two land in one coordinate system.
        - Invariant to the order of frames; NOT invariant to rotation, so callers align first.

    Note:
        - Components carry an arbitrary sign, so anything built on this must not depend on it
          (W2 between two clouds in the same basis does not).
        - ``num_components`` is capped at min(K, 3N), the number of singular vectors available.
    """
    if ensemble.shape[1:] != basis_ensemble.shape[1:]:
        raise ValueError(
            f"Ensembles must have the same residues, got {tuple(ensemble.shape)} and {tuple(basis_ensemble.shape)}"
        )
    flat = ensemble.reshape(len(ensemble), -1)
    basis_flat = basis_ensemble.reshape(len(basis_ensemble), -1)

    available = min(basis_flat.shape)  # Vh has min(K, 3N) rows with full_matrices=False
    if not 1 <= num_components <= available:
        raise ValueError(f"num_components must be in [1, {available}], got {num_components}")

    mean = basis_flat.mean(dim=0)  # [3N], one mean per coordinate
    _, _, vh = torch.linalg.svd(basis_flat - mean, full_matrices=False)
    components = vh[:num_components]  # [num_components, 3N]
    return (flat - mean) @ components.mT


def pca_w2(
    ensemble: torch.Tensor,
    reference: torch.Tensor,
    fit: PCAW2FIT,
    num_components: int = 2,
) -> torch.Tensor:
    """Return the 2-Wasserstein distance between two ensembles in a shared PCA subspace.

    This is the metric that tests conformational *structure* rather than spread: an ensemble
    of isotropic noise with the right RMSF scores well on pairwise RMSD and badly here.

    Shapes:
        - ensemble: [M, N, 3]; reference: [K, N, 3] with matching N; output: scalar (Å)

    Args:
        fit: which frames define the subspace.
            "reference" - PCA on the reference ensemble alone (AlphaFlow's "MD PCA W2").
            "joint" - PCA on an equal-weight pool of both (AlphaFlow's "Joint PCA W2").
              Each ensemble contributes its own covariance regardless of M vs K, so the one
              with more frames does not decide the components on its own.

    Contract:
        - Raises ValueError for an unknown ``fit``, mismatched N, or too few frames.
        - Symmetric in its two ensembles when fit="joint"; not when fit="reference".
        - Both ensembles must already be aligned (see docs/evaluation-protocol.md §5).

    The distance is the Bures-Wasserstein (Gaussian) closed form on the projected clouds,
    which is what the ensemble papers report; an empirical optimal-transport solve would be a
    different metric and would not reproduce their numbers.
    """
    _check_ensemble(ensemble)
    _check_ensemble(reference)
    if ensemble.shape[1:] != reference.shape[1:]:
        raise ValueError(
            f"Ensembles must have the same residues, got {tuple(ensemble.shape)} and {tuple(reference.shape)}"
        )

    if fit == "reference":
        basis = reference
    elif fit == "joint":
        # Scale each block by 1/sqrt(frames) so both contribute their own covariance to the
        # basis: otherwise the ensemble with more frames dictates the components on its own.
        centred_reference = (reference - reference.mean(dim=0)) / math.sqrt(len(reference))
        centred_ensemble = (ensemble - ensemble.mean(dim=0)) / math.sqrt(len(ensemble))
        basis = torch.cat([centred_reference, centred_ensemble])
    else:
        raise ValueError(f"fit must be 'reference' or 'joint', got {fit!r}")

    projected_reference = pca_projection(reference, basis, num_components)
    projected_ensemble = pca_projection(ensemble, basis, num_components)
    # Bures-Wasserstein: the Gaussian closed form, which is what the ensemble papers report.
    distance = bures_wasserstein_distance(
        projected_ensemble.mean(dim=0),
        projected_reference.mean(dim=0),
        projected_ensemble.mT.cov(),
        projected_reference.mT.cov(),
    )
    return distance.reshape(())  # POT returns [1]; every other metric here returns a scalar
