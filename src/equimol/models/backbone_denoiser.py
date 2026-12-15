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

"""A Backbone as a noise predictor: the model BackboneDiffusionTask trains.

A Backbone maps a graph to updated positions; a diffusion task needs predicted noise at a given
timestep. This module adapts one to the other, and owns the two things the backbone contract has
no room for: the timestep, embedded here and concatenated onto ``h`` so its learned weights sit
inside the model, where the optimizer and the checkpoint can see them; and the parameterisation,
since ``BackboneOutput.pos`` is updated positions, and it is the displacement ``pos - x`` that
predicts the noise.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from equimol.backbones.base import Backbone
from equimol.graphs.batch import GraphBatch
from equimol.layers.time import TimestepEmbedding


class BackboneDenoiser(nn.Module):
    """Predicts coordinate noise with an equivariant backbone, conditioned on the timestep.

    Shapes:
        - graph.h: [N, F]; graph.x: [N, 3]; t: [B] with B = graph.num_graphs
        - output: [N, 3], the predicted noise in the same normalised units the task corrupts in

    The backbone sees ``F + time_dim`` node features, so build it with
    ``in_dim=pipeline.node_dim + time_dim``:

        denoiser = BackboneDenoiser(EGNN(in_dim=pipeline.node_dim + 32, edge_dim=pipeline.edge_dim),
                                    time_dim=32)

    Symmetry: the prediction is the backbone's coordinate displacement, so it rotates with the
    structure and is unchanged by translating it — which is what epsilon does, since the forward
    process adds noise to coordinates already centred.
    """

    def __init__(
        self,
        backbone: Backbone,
        *,
        time_dim: int = 32,
        embedding_dim: int | None = None,
        hidden_dim: int | None = None,
    ) -> None:
        """Wrap ``backbone`` and build the timestep embedding.

        Args:
            backbone: Any Backbone that updates positions. Its ``in_dim`` must leave room for the
                timestep features.
            time_dim: Width of the timestep features appended to every node.
            embedding_dim: Width of the sinusoidal features the embedding MLP reads.
                Defaults to ``time_dim``.
            hidden_dim: Width of that MLP's hidden layer. Defaults to ``time_dim``.

        Raises:
            ValueError: If ``time_dim`` is not positive, or the backbone does not update
                positions — without a coordinate update there is no displacement to read a
                prediction from.
        """
        super().__init__()
        if time_dim <= 0:
            raise ValueError(f"BackboneDenoiser expects a positive time_dim, got {time_dim}")
        if not backbone.updates_positions:
            raise ValueError(
                "BackboneDenoiser predicts noise from the backbone's coordinate update, so the "
                "backbone must update positions"
            )

        self.backbone = backbone
        self.time_dim = time_dim
        self.time_embedding = TimestepEmbedding(
            embedding_dim=embedding_dim or time_dim,
            hidden_dim=hidden_dim or time_dim,
            output_dim=time_dim,
        )

    def forward(self, graph: GraphBatch, t: torch.Tensor) -> torch.Tensor:
        """Return the predicted noise for every node, shape [N, 3].

        ``t`` holds one timestep per graph and is gathered to nodes through ``graph.batch``, so
        every atom of a protein is told the same noise level — the only state a sampler ever
        produces.

        Raises:
            ValueError: If ``t`` is not one timestep per graph, or the backbone returned no
                positions.
        """
        if t.ndim != 1:
            raise ValueError(f"BackboneDenoiser expects t with shape [B], got {tuple(t.shape)}")
        if t.shape[0] != graph.num_graphs:
            raise ValueError(
                f"BackboneDenoiser expects one timestep per graph: t has {t.shape[0]} entries "
                f"for {graph.num_graphs} graphs"
            )

        features = self.time_embedding(t).to(graph.h.dtype)  # [B, time_dim]
        conditioned = torch.cat([graph.h, features[graph.batch]], dim=-1)  # [N, F + time_dim]
        output = self.backbone(replace(graph, h=conditioned))
        if output.pos is None:
            raise ValueError("BackboneDenoiser needs a backbone that fills BackboneOutput.pos")
        return output.pos - graph.x
