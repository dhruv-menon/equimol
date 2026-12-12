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

"""EGNN: E(n)-equivariant graph neural network.

Satorras, Hoogeboom & Welling, "E(n) Equivariant Graph Neural Networks", ICML 2021.
https://arxiv.org/abs/2102.09844

Differences from the paper (all inherited from equimol.layers.EGNNLayer):
    - The coordinate update uses the normalised direction (x_i - x_j) / ||x_i - x_j|| rather
      than the raw difference of equation 4, so a node's step does not grow with its distance
      from its neighbours.
    - The per-edge coordinate weight is bounded: tanh(phi_x(m_ij)) * coord_step_size, instead
      of the unbounded linear output of equation 4.
    - h is updated residually and then LayerNorm-ed, where equation 6 replaces it outright.
    - Messages are aggregated at the destination node of each directed edge, so an undirected
      graph must contain both directions.
"""

from __future__ import annotations

from torch import nn

from equimol.backbones.base import Backbone, BackboneOutput
from equimol.backbones.registry import register
from equimol.graphs.batch import GraphBatch
from equimol.layers.egnn import EGNNLayer


@register("egnn")
class EGNN(Backbone):
    """Stack of EGNN layers behind the backbone contract.

    Outputs:
        scalars: [N, hidden_dim], invariant.
        pos: [N, 3] updated positions if ``update_coords``, else None.
        vectors, irreps: None.
    """

    symmetry = "E3"  # distances only: mirror images give the same scalars

    def __init__(
        self,
        in_dim: int,
        edge_dim: int = 0,
        hidden_dim: int = 128,
        num_layers: int = 4,
        message_dim: int = 128,
        update_coords: bool = True,
        residual: bool = True,
        dropout: float = 0.0,
        coord_step_size: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.update_coords = update_coords
        self.input_projection = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            EGNNLayer(
                hidden_dim=hidden_dim,
                edge_attr_dim=edge_dim,
                message_dim=message_dim,
                residual=residual,
                update_coords=update_coords,
                dropout=dropout,
                coord_step_size=coord_step_size,
            )
            for _ in range(num_layers)
        )

    @property
    def scalar_dim(self) -> int:
        return self.hidden_dim

    @property
    def updates_positions(self) -> bool:
        return self.update_coords

    def forward(self, graph: GraphBatch) -> BackboneOutput:
        h = self.input_projection(graph.h)
        x = graph.x
        for layer in self.layers:
            h, x = layer(h, x, graph.edge_index, graph.edge_attr)
        return BackboneOutput(scalars=h, pos=x if self.update_coords else None)
