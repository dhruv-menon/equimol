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

"""GraphPipeline: one inductive bias, as a single swappable module."""

from __future__ import annotations

import torch
from torch import nn

from equimol.graphs import GraphBatch
from equimol.pipeline.base import EdgeFeaturizer, GraphBuilder, NodeFeaturizer
from equimol.structure import StructureBatch


class GraphPipeline(nn.Module):
    """Turns a StructureBatch into the GraphBatch a backbone consumes.

    Args:
        builder: decides the edges.
        node_featurizers: at least one; their outputs are concatenated along the feature axis.
        edge_featurizers: may be empty, in which case edge_attr is None.

    The model reads ``node_dim`` and ``edge_dim`` to size its layers before seeing any data.
    """

    def __init__(
        self,
        builder: GraphBuilder,
        node_featurizers: list[NodeFeaturizer],
        edge_featurizers: list[EdgeFeaturizer] | None = None,
    ) -> None:
        super().__init__()
        if not node_featurizers:
            raise ValueError("GraphPipeline needs at least one node featurizer")
        # Assigning a Module registers it; ModuleList does the same for lists, so every
        # component's parameters and buffers follow .to(device) and land in state_dict().
        self.builder = builder
        self.node_featurizers = nn.ModuleList(node_featurizers)
        self.edge_featurizers = nn.ModuleList(edge_featurizers)

    @property
    def node_dim(self) -> int:
        """Total node feature width: the sum of the node featurizers' out_dim."""
        return sum(f.out_dim for f in self.node_featurizers)

    @property
    def edge_dim(self) -> int:
        """Total edge feature width; 0 when there are no edge featurizers."""
        return sum(f.out_dim for f in self.edge_featurizers)

    def forward(self, structures: StructureBatch) -> GraphBatch:
        """Build the graph and its features from ``structures``.

        During sampling, call it on ``structures.with_pos(x_t)`` to rebuild the graph from the
        current positions.
        """
        edge_index = self.builder(structures)
        h = torch.cat([f(structures) for f in self.node_featurizers], dim=1)  # [N, node_dim]
        edge_attr = None
        if self.edge_featurizers:
            edge_attr = torch.cat([f(structures, edge_index) for f in self.edge_featurizers], dim=1)  # [E, edge_dim]
        return GraphBatch(
            h=h,
            x=structures.pos,
            edge_index=edge_index,
            batch=structures.batch,
            num_graphs=structures.num_structures,
            edge_attr=edge_attr,
            node_mask=structures.node_mask,
        )
