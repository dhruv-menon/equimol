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
    """Predict coordinate noise from position updates or a vector readout.

    Shapes:
        - graph.h: [N, F]; graph.x: [N, 3]; t: [B] with B = graph.num_graphs
        - output: [N, 3], the predicted noise in the same normalised units the task corrupts in

    The backbone input width includes the timestep embedding: ``F + time_dim``.
    """

    def __init__(
        self,
        backbone: Backbone,
        *,
        time_dim: int = 32,
        embedding_dim: int | None = None,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if time_dim <= 0:
            raise ValueError(f"BackboneDenoiser expects a positive time_dim, got {time_dim}")
        if not backbone.updates_positions and not backbone.vector_dim:
            raise ValueError("BackboneDenoiser needs a backbone that can update positions or return vectors")

        self.backbone = backbone
        self.time_dim = time_dim
        self.time_embedding = TimestepEmbedding(
            embedding_dim=embedding_dim or time_dim,
            hidden_dim=hidden_dim or time_dim,
            output_dim=time_dim,
        )
        self.vector_readout = (
            None if backbone.updates_positions else nn.Linear(backbone.vector_dim, 1, bias=False)
        )

    def forward(self, graph: GraphBatch, t: torch.Tensor) -> torch.Tensor:
        """Return noise [N, 3] with one timestep per graph."""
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
        if self.vector_readout is not None:
            if output.vectors is None:
                raise ValueError("BackboneDenoiser needs a backbone that fills BackboneOutput.vectors")
            return self.vector_readout(output.vectors.mT).squeeze(-1)
        if output.pos is None:
            raise ValueError("BackboneDenoiser needs a backbone that fills BackboneOutput.pos")
        return output.pos - graph.x
