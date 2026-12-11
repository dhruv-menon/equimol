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

"""Node and edge featurizers: what nodes and edges look like to the model.

Every featurizer returns floats in the dtype of ``structures.pos``, so GraphPipeline can
concatenate their outputs directly.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from equimol.layers import GaussianRadialBasis
from equimol.pipeline.base import EdgeFeaturizer, NodeFeaturizer
from equimol.structure import RESIDUE_TYPES, StructureBatch


def _require_protein(structures: StructureBatch, featurizer: str) -> None:
    if not structures.is_protein:
        raise ValueError(f"{featurizer} needs a protein StructureBatch")


class ResidueTypeOneHot(NodeFeaturizer):
    """One-hot of each node's residue type: [N, len(RESIDUE_TYPES)]. Needs a protein batch."""

    @property
    def out_dim(self) -> int:
        return len(RESIDUE_TYPES)

    def forward(self, structures: StructureBatch) -> torch.Tensor:
        _require_protein(structures, "ResidueTypeOneHot")
        one_hot = F.one_hot(structures.residue_type.long(), num_classes=self.out_dim)
        return one_hot.to(structures.pos.dtype)


class SequenceSeparation(EdgeFeaturizer):
    """How far apart two connected residues are along the chain: [E, 2]. Needs a protein batch.

    Column 0 is log1p(|residue_index[src] - residue_index[dst]|) for edges within a chain and 0
    for edges between chains, where sequence distance means nothing. Column 1 flags those
    between-chain edges. log1p keeps near neighbours (1, 2, 3 apart) distinct while compressing
    long-range separations into a small range, so no edge dominates the input scale.
    """

    @property
    def out_dim(self) -> int:
        return 2

    def forward(self, structures: StructureBatch, edge_index: torch.Tensor) -> torch.Tensor:
        _require_protein(structures, "SequenceSeparation")
        src, dst = edge_index
        dtype = structures.pos.dtype
        separation = (structures.residue_index[src] - structures.residue_index[dst]).abs().to(dtype)
        same_chain = structures.chain_id[src] == structures.chain_id[dst]

        # Mask rather than index, so row k still describes edge k.
        scaled = torch.where(same_chain, torch.log1p(separation), torch.zeros((), dtype=dtype))
        return torch.stack([scaled, (~same_chain).to(dtype)], dim=1)


class DistanceRBF(EdgeFeaturizer):
    """Edge length expanded in Gaussian radial basis functions: [E, num_basis].

    Centres are evenly spaced on [0, cutoff]; edges longer than ``cutoff`` get all-zero features.
    With RadiusBuilder, use the same cutoff. With KNNBuilder, edges have no length limit, so pick
    a cutoff above the longest k-NN distance you expect or those edges lose their length signal.
    Works for molecules and proteins alike. Wraps equimol.layers.GaussianRadialBasis.
    """

    def __init__(self, num_basis: int = 16, cutoff: float = 10.0) -> None:
        super().__init__()
        self.rbf = GaussianRadialBasis(num_basis=num_basis, cutoff=cutoff)

    @property
    def out_dim(self) -> int:
        return self.rbf.num_basis

    def forward(self, structures: StructureBatch, edge_index: torch.Tensor) -> torch.Tensor:
        return self.rbf(structures.pos, edge_index)
