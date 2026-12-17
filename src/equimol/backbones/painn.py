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

"""PaiNN scalar and vector backbone (Schütt, Unke & Gastegger, ICML 2021)."""

from __future__ import annotations

import torch
from torch import nn

from equimol.backbones.base import Backbone, BackboneOutput
from equimol.backbones.registry import register
from equimol.graphs.batch import GraphBatch
from equimol.utils import segment_sum


class PaiNNBlock(nn.Module):
    """Residual message passing and atomwise mixing on fixed geometry."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.node_message = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )
        self.edge_filter = nn.Sequential(
            nn.Linear(edge_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )
        self.channel_u = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.channel_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.update = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

    def message(
        self,
        scalars: torch.Tensor,
        vectors: torch.Tensor,
        edge_index: torch.Tensor,
        direction: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sum scalar [N, H] and vector [N, H, 3] residuals at edge destinations."""
        src, dst = edge_index
        gates = self.node_message(scalars)[src] * self.edge_filter(edge_features)
        scalar_gate, carry_gate, direction_gate = gates.chunk(3, dim=-1)
        vector_message = carry_gate[..., None] * vectors[src] + direction_gate[..., None] * direction[:, None, :]
        num_nodes = scalars.shape[0]
        delta_scalars = segment_sum(scalar_gate, dst, num_nodes)
        delta_vectors = segment_sum(vector_message.flatten(start_dim=1), dst, num_nodes)
        return delta_scalars, delta_vectors.reshape_as(vectors)

    def mix(self, scalars: torch.Tensor, vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mix vector channels and use xyz contractions to update scalars."""
        mixed_u = self.channel_u(vectors.mT).mT
        mixed_v = self.channel_v(vectors.mT).mT
        magnitude = torch.linalg.vector_norm(mixed_v, dim=-1)
        dot = (mixed_u * mixed_v).sum(dim=-1)
        gates = self.update(torch.cat((scalars, magnitude), dim=-1))
        scalar_shift, dot_gate, vector_gate = gates.chunk(3, dim=-1)
        return scalar_shift + dot_gate * dot, vector_gate[..., None] * mixed_u

    def forward(
        self,
        scalars: torch.Tensor,
        vectors: torch.Tensor,
        edge_index: torch.Tensor,
        direction: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        delta_scalars, delta_vectors = self.message(scalars, vectors, edge_index, direction, edge_features)
        scalars = scalars + delta_scalars
        vectors = vectors + delta_vectors
        delta_scalars, delta_vectors = self.mix(scalars, vectors)
        return scalars + delta_scalars, vectors + delta_vectors


@register("painn")
class PaiNN(Backbone):
    """Return invariant scalars [N, H] and polar vectors [N, H, 3]."""

    symmetry = "E3"

    def __init__(self, in_dim: int, edge_dim: int = 0, hidden_dim: int = 128, num_layers: int = 4) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_projection = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(PaiNNBlock(hidden_dim, edge_dim) for _ in range(num_layers))

    @property
    def scalar_dim(self) -> int:
        return self.hidden_dim

    @property
    def vector_dim(self) -> int:
        return self.hidden_dim

    def forward(self, graph: GraphBatch) -> BackboneOutput:
        scalars = self.input_projection(graph.h)
        vectors = scalars.new_zeros((*scalars.shape, 3))
        edge_index = graph.edge_index.long()
        src, dst = edge_index
        relative = graph.x[src] - graph.x[dst]
        distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
        direction = relative / torch.where(distance > 0, distance, 1.0)
        edge_features = distance if graph.edge_attr is None else torch.cat((distance, graph.edge_attr), dim=-1)
        for layer in self.layers:
            scalars, vectors = layer(scalars, vectors, edge_index, direction, edge_features)
        return BackboneOutput(scalars=scalars, vectors=vectors)
