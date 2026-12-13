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
from ot import emd2
from ot.gaussian import bures_wasserstein_distance

from equimol.geometry.alignment import rmsd, superimpose

PCAW2FIT = Literal["reference", "joint"]
PCAW2ESTIMATOR = Literal["gaussian", "empirical"]


def _check_ensemble(ensemble: torch.Tensor, min_frames: int = 2) -> None:
    """Raise ValueError unless ``ensemble`` is a float [M, N, 3] tensor with M >= min_frames."""
    if ensemble.ndim != 3 or ensemble.shape[-1] != 3:
        raise ValueError(f"Expected ensemble with shape [M, N, 3], got {tuple(ensemble.shape)}")
    if not ensemble.is_floating_point():
        raise ValueError(f"Expected a floating point ensemble, got {ensemble.dtype}")
    if ensemble.shape[0] < min_frames:
        raise ValueError(f"Expected at least {min_frames} frames, got {ensemble.shape[0]}")


def _check_same_residues(a: torch.Tensor, b: torch.Tensor) -> None:
    """Raise ValueError unless two ensembles describe the same residues in the same order."""
    if a.shape[1:] != b.shape[1:]:
        raise ValueError(f"Ensembles must have the same residues, got {tuple(a.shape)} and {tuple(b.shape)}")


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
    _check_same_residues(ensemble, reference_ensemble)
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
    """Project ensemble [M, N, 3] onto the top components of basis_ensemble [K, N, 3] -> [M, num_components].

    Both are centred on the basis mean, so the offset between them survives. Callers align first:
    this is not rotation invariant. Component signs are arbitrary, so anything built on this must
    not depend on them.
    """
    _check_same_residues(ensemble, basis_ensemble)
    flat = ensemble.reshape(len(ensemble), -1)
    basis_flat = basis_ensemble.reshape(len(basis_ensemble), -1)

    max_components = min(basis_flat.shape)  # rows of vh with full_matrices=False
    if not 1 <= num_components <= max_components:
        raise ValueError(f"num_components must be in [1, {max_components}], got {num_components}")

    mean = basis_flat.mean(dim=0)  # [3N], one per coordinate
    _, _, vh = torch.linalg.svd(basis_flat - mean, full_matrices=False)
    return (flat - mean) @ vh[:num_components].mT


def pca_w2(
    ensemble: torch.Tensor,
    reference: torch.Tensor,
    fit: PCAW2FIT,
    num_components: int = 2,
    estimator: PCAW2ESTIMATOR = "gaussian",
) -> torch.Tensor:
    """Return the 2-Wasserstein distance (Å) between two ensembles in a shared PCA subspace.

    Takes ensemble [M, N, 3] and reference [K, N, 3]; M and K may differ, N must match.

    Unlike pairwise RMSD, this tests conformational structure rather than spread: isotropic noise
    with the right RMSF scores well there and badly here.

    ``fit`` picks the subspace: "reference" uses the reference alone (AlphaFlow's "MD PCA W2"),
    "joint" an equal-weight pool of both ("Joint PCA W2"), which is symmetric in the two ensembles
    where "reference" is not. Both must already be aligned (docs/evaluation-protocol.md §5).

    ``estimator`` picks how W2 is computed on the projected clouds:
        "gaussian" - the Bures-Wasserstein closed form. Unbiased in the sample size, so an
          ensemble that matches the reference scores ~0 however few frames it has.
        "empirical" - an exact optimal-transport solve, which is what AlphaFlow's
          scripts/analyze_ensembles.py does. Use it only to reproduce published tables: it
          carries a finite-sample floor, scoring ~0.35 on this data for a 250-frame subsample
          of the very trajectory it came from, where "gaussian" gives ~0.05.

    The result is divided by sqrt(N), following AlphaFlow, so proteins of different sizes are
    comparable and the numbers sit on the same scale as published ones. Without it, W2 in the
    flattened 3N space grows with chain length on its own.
    """
    _check_ensemble(ensemble)
    _check_ensemble(reference)
    _check_same_residues(ensemble, reference)

    if fit == "reference":
        basis = reference
    elif fit == "joint":
        # 1/sqrt(frames) makes each block contribute its own covariance: without it the
        # ensemble with more frames decides the components on its own.
        centred_reference = (reference - reference.mean(dim=0)) / math.sqrt(len(reference))
        centred_ensemble = (ensemble - ensemble.mean(dim=0)) / math.sqrt(len(ensemble))
        basis = torch.cat([centred_reference, centred_ensemble])
    else:
        raise ValueError(f"fit must be 'reference' or 'joint', got {fit!r}")

    projected_reference = pca_projection(reference, basis, num_components)
    projected_ensemble = pca_projection(ensemble, basis, num_components)

    if estimator == "gaussian":
        distance = bures_wasserstein_distance(
            projected_ensemble.mean(dim=0),
            projected_reference.mean(dim=0),
            projected_ensemble.mT.cov(),
            projected_reference.mT.cov(),
        ).reshape(())  # POT returns [1]; the other metrics return scalars
    elif estimator == "empirical":
        distance = _empirical_w2(projected_ensemble, projected_reference)
    else:
        raise ValueError(f"estimator must be 'gaussian' or 'empirical', got {estimator!r}")

    return distance / math.sqrt(ensemble.shape[1])


def _empirical_w2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact optimal-transport W2 between two point clouds with uniform weights.

    With equal cloud sizes this is the assignment problem AlphaFlow solves with
    scipy.optimize.linear_sum_assignment; ot.emd2 gives the same answer to 1e-6 and generalises
    to unequal sizes, so POT stays the only solver equimol depends on.
    """
    weights_a = torch.full((len(a),), 1.0 / len(a), dtype=torch.float64, device=a.device)
    weights_b = torch.full((len(b),), 1.0 / len(b), dtype=torch.float64, device=b.device)
    cost = torch.cdist(a, b).square().double()
    return emd2(weights_a, weights_b, cost).sqrt().to(a.dtype)
