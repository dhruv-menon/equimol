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

"""Graph builders: which nodes are connected."""

from __future__ import annotations

import torch

from equimol.graphs import knn_graph, radius_graph
from equimol.pipeline.base import GraphBuilder
from equimol.structure import StructureBatch


class KNNBuilder(GraphBuilder):
    """Connects each node to its k nearest neighbours in the same structure.

    Directed: j -> i for each of i's k nearest j, so every node receives exactly k messages
    (fewer in a structure with at most k nodes, where every pair is connected). Typical use for
    the flagship: k-NN over Cα atoms (ca_only() first).

    Nodes marked False in ``structures.node_mask`` are left out of the graph entirely. Their
    coordinates are placeholders, and after centring a placeholder sits at the origin, inside the
    structure, where it would otherwise be picked as a near neighbour of real atoms.

    With include_bonds, add known bonds between present nodes and deduplicate edges.
    """

    def __init__(self, k: int, *, include_bonds: bool = False) -> None:
        super().__init__()
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        self.k = k
        self.include_bonds = include_bonds

    def forward(self, structures: StructureBatch) -> torch.Tensor:
        # knn_graph returns (node, neighbour) pairs. Message passing sums at dst, so flip them:
        # each node then receives from its k nearest neighbours.
        edges = knn_graph(
            structures.pos, self.k, batch=structures.batch, node_mask=structures.node_mask
        ).flip(0)
        bonds = structures.bond_index
        if not self.include_bonds or bonds is None or not bonds.numel():
            return edges
        if structures.node_mask is not None:
            bonds = bonds[:, structures.node_mask[bonds.long()].all(dim=0)]
        num_nodes = structures.num_atoms
        src, dst = torch.cat((edges, bonds), dim=1)
        keys = (src * num_nodes + dst).unique()
        return torch.stack((keys // num_nodes, keys % num_nodes))

    def extra_repr(self) -> str:
        return f"k={self.k}, include_bonds=True" if self.include_bonds else f"k={self.k}"


class RadiusBuilder(GraphBuilder):
    """Connects every pair of nodes in the same structure at most ``cutoff`` Angstrom apart.

    Both directions of each pair are included. Unlike k-NN, the number of edges per node varies
    with local density. Nodes marked False in ``structures.node_mask`` are left out entirely.
    """

    def __init__(self, cutoff: float) -> None:
        super().__init__()
        if cutoff <= 0:
            raise ValueError(f"cutoff must be positive, got {cutoff}")
        self.cutoff = cutoff

    def forward(self, structures: StructureBatch) -> torch.Tensor:
        # "Within cutoff" is symmetric, so radius_graph already returns both directions of every
        # pair and no flip is needed (unlike KNNBuilder).
        return radius_graph(
            structures.pos, self.cutoff, batch=structures.batch, node_mask=structures.node_mask
        )

    def extra_repr(self) -> str:
        return f"cutoff={self.cutoff}"
