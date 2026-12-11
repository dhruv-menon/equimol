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

"""The three interfaces every inductive bias in the zoo is built from.

A GraphPipeline combines one GraphBuilder (which nodes are connected) with NodeFeaturizers
(what each node looks like) and EdgeFeaturizers (what each edge looks like):

    StructureBatch --builder--> edge_index
                   --node featurizers--> h
                   --edge featurizers--> edge_attr      => GraphBatch

Conventions shared by all three:
    - Nodes are the atoms of the StructureBatch they are given, in order. None of them adds,
      drops or reorders nodes; choose the node set before the pipeline (e.g. ca_only()).
    - Positions are read from ``structures.pos``, the single source of truth. To rebuild the
      graph from new positions (every sampling step), pass ``structures.with_pos(x)``.
    - Outputs are invariant to rotating and translating ``structures.pos``: features may use
      distances, never raw coordinates.
    - Work on the whole batch at once (use ``structures.batch``); never split it into
      per-structure Python loops.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from equimol.structure import StructureBatch


class GraphBuilder(nn.Module, ABC):
    """Decides which nodes are connected."""

    @abstractmethod
    def forward(self, structures: StructureBatch) -> torch.Tensor:
        """Return directed edges src -> dst between the atoms of ``structures``.

        Returns:
            edge_index: [2, E] long. Never links two structures, no self-loops.
        """


class NodeFeaturizer(nn.Module, ABC):
    """Computes invariant per-node features."""

    @property
    @abstractmethod
    def out_dim(self) -> int:
        """F, the width of the features this featurizer returns."""

    @abstractmethod
    def forward(self, structures: StructureBatch) -> torch.Tensor:
        """Return h: [N, out_dim] float."""


class EdgeFeaturizer(nn.Module, ABC):
    """Computes invariant per-edge features."""

    @property
    @abstractmethod
    def out_dim(self) -> int:
        """D, the width of the features this featurizer returns."""

    @abstractmethod
    def forward(self, structures: StructureBatch, edge_index: torch.Tensor) -> torch.Tensor:
        """Return edge_attr: [E, out_dim] float, row k describing edge_index[:, k]."""
