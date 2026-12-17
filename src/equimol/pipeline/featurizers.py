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

import math

import torch
import torch.nn.functional as F

from equimol.layers import GaussianRadialBasis
from equimol.pipeline.base import EdgeFeaturizer, NodeFeaturizer
from equimol.structure import ATOM_NAMES, BACKBONE_ATOMS, RESIDUE_TYPES, StructureBatch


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


class BackboneAtomOneHot(NodeFeaturizer):
    """Encode N, CA, C and O in backbone order."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "codes", torch.tensor([ATOM_NAMES.index(name) for name in BACKBONE_ATOMS]),
            persistent=False,
        )

    @property
    def out_dim(self) -> int:
        return len(BACKBONE_ATOMS)

    def forward(self, structures: StructureBatch) -> torch.Tensor:
        _require_protein(structures, "BackboneAtomOneHot")
        return (structures.atom_name[:, None] == self.codes).to(structures.pos.dtype)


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


def _bonded_edges(structures: StructureBatch, edge_index: torch.Tensor) -> torch.Tensor:
    bonds = structures.bond_index
    if bonds is None or not bonds.numel():
        return torch.zeros_like(edge_index[0], dtype=torch.bool)
    num_nodes = structures.num_atoms
    edge_src, edge_dst = edge_index.long()
    bond_src, bond_dst = bonds.long()
    return torch.isin(edge_src * num_nodes + edge_dst, bond_src * num_nodes + bond_dst)


class BondedFlag(EdgeFeaturizer):
    """Flag edges found in the fixed topology."""

    @property
    def out_dim(self) -> int:
        return 1

    def forward(self, structures: StructureBatch, edge_index: torch.Tensor) -> torch.Tensor:
        return _bonded_edges(structures, edge_index)[:, None].to(structures.pos.dtype)


class BackboneBondDistance(EdgeFeaturizer):
    """One-hot N–CA, CA–C, C–O, C–N and log distance relative to the nominal bond length.

    Only known covalent bonds with present endpoints contribute. Distances use the
    current coordinates. Nominal lengths are the Engh–Huber peptide reference values.
    """

    def __init__(self, angstroms_per_unit: float = 1.0) -> None:
        super().__init__()
        if not math.isfinite(angstroms_per_unit) or angstroms_per_unit <= 0:
            raise ValueError("angstroms_per_unit must be finite and positive")
        pairs = (("N", "CA"), ("CA", "C"), ("C", "O"), ("C", "N"))
        codes = torch.tensor([sorted(ATOM_NAMES.index(atom) for atom in pair) for pair in pairs])
        self.register_buffer("pair_keys", codes[:, 0] * len(ATOM_NAMES) + codes[:, 1], persistent=False)
        self.register_buffer(
            "reference_lengths", torch.tensor([1.458, 1.525, 1.231, 1.329]) / angstroms_per_unit,
            persistent=False,
        )

    @property
    def out_dim(self) -> int:
        return self.pair_keys.numel() + 1

    def forward(self, structures: StructureBatch, edge_index: torch.Tensor) -> torch.Tensor:
        _require_protein(structures, "BackboneBondDistance")
        src, dst = edge_index.long()
        src_atom, dst_atom = structures.atom_name[src].long(), structures.atom_name[dst].long()
        pair_keys = torch.minimum(src_atom, dst_atom) * len(ATOM_NAMES) + torch.maximum(src_atom, dst_atom)
        bond_types = pair_keys[:, None] == self.pair_keys
        keep = _bonded_edges(structures, edge_index) & bond_types.any(dim=-1)
        if structures.node_mask is not None:
            keep = keep & structures.node_mask[src] & structures.node_mask[dst]

        pos = structures.pos
        one_hot = bond_types[keep].to(pos.dtype)
        reference = (one_hot * self.reference_lengths.to(pos.dtype)).sum(dim=-1)
        distance = torch.linalg.vector_norm(pos[src[keep]] - pos[dst[keep]], dim=-1)
        stretch = (distance / reference).clamp_min(torch.finfo(pos.dtype).eps).log()
        out = pos.new_zeros((edge_index.shape[1], self.out_dim))
        out[keep] = torch.cat((one_hot, stretch[:, None]), dim=-1)
        return out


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
