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

"""The contract every backbone meets.

    GraphBatch --backbone--> BackboneOutput --head--> task output (energy, property, velocity, ...)

Conventions:
    - One input: a GraphBatch. Conditioning (e.g. a diffusion time embedding) is added to
      ``graph.h`` by the caller before the backbone sees it.
    - Backbones never pool to one value per graph and never know about the task; heads do that.
    - Richer models also fill the simpler fields: an irreps model puts its l=0 part in
      ``scalars`` and its l=1 part, as Cartesian xyz, in ``vectors``. So any head that only
      needs scalars works with every backbone.
    - Capabilities are declared up front (``scalar_dim``, ``vector_dim``, ``updates_positions``,
      ``irreps_out``, ``symmetry``), so a head can refuse an incompatible backbone when it is
      built, not halfway through training.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn

from equimol.graphs.batch import GraphBatch

SYMMETRIES = ("E3", "SE3")


@dataclass(frozen=True)
class BackboneOutput:
    """What a backbone returns. N is the number of nodes in the GraphBatch it was given.

    Fields:
        scalars: [N, F] float, invariant node features. Always present.
        vectors: [N, C, 3] float, l=1 features in Cartesian xyz, or None.
        pos: [N, 3] float, updated node positions (not a displacement), or None if the
            backbone does not move nodes.
        irreps: [N, D] float, raw e3nn features laid out as the backbone's ``irreps_out``, or None.
    """

    scalars: torch.Tensor
    vectors: torch.Tensor | None = None
    pos: torch.Tensor | None = None
    irreps: torch.Tensor | None = None

    def __post_init__(self) -> None:
        # Cheap checks only: this runs on every forward pass.
        if self.scalars.ndim != 2:
            raise ValueError(f"BackboneOutput.scalars must have shape [N, F], got {tuple(self.scalars.shape)}")
        n = self.num_nodes
        # field: (layout for the error message, number of dims, required last dim or None)
        layouts = {
            "scalars": ("[N, F]", 2, None),
            "vectors": ("[N, C, 3]", 3, 3),
            "pos": ("[N, 3]", 2, 3),
            "irreps": ("[N, D]", 2, None),
        }
        for name, (layout, ndim, last) in layouts.items():
            value = getattr(self, name)
            if value is None:
                continue
            if value.ndim != ndim or value.shape[0] != n or (last is not None and value.shape[-1] != last):
                raise ValueError(f"BackboneOutput.{name} must have shape {layout} with N={n}, got {tuple(value.shape)}")
            if not value.is_floating_point():
                raise ValueError(f"BackboneOutput.{name} must be floating point, got {value.dtype}")

    @property
    def num_nodes(self) -> int:
        """N."""
        return self.scalars.shape[0]


class Backbone(nn.Module, ABC):
    """Base class for every backbone.

    Subclasses must:
        - set the class attribute ``symmetry`` to one of SYMMETRIES:
            "E3":  outputs are unchanged by rotations, translations AND reflections. Such a
                   model cannot tell a structure from its mirror image (EGNN, SchNet, PaiNN,
                   and MACE/NequIP when their scalars are parity-even 0e).
            "SE3": rotations and translations only; mirror images can differ (e.g. models
                   using cross products or residue frames, such as IPA).
        - implement ``scalar_dim`` and ``forward``.
        - override ``vector_dim``, ``updates_positions`` or ``irreps_out`` if they produce
          those outputs.
        - take ``in_dim`` and ``edge_dim`` (the GraphPipeline's node_dim and edge_dim) as
          constructor arguments, so ``build(name, in_dim=..., edge_dim=..., **cfg)`` works for all.
    """

    symmetry: ClassVar[str]

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if inspect.isabstract(cls):
            return  # intermediate base class, never instantiated
        symmetry = getattr(cls, "symmetry", None)
        if symmetry not in SYMMETRIES:
            raise TypeError(f"{cls.__name__}.symmetry must be one of {SYMMETRIES}, got {symmetry!r}")

    @property
    @abstractmethod
    def scalar_dim(self) -> int:
        """F, the width of ``scalars``."""

    @property
    def vector_dim(self) -> int:
        """C, the number of vector channels; 0 when ``vectors`` is always None."""
        return 0

    @property
    def updates_positions(self) -> bool:
        """Whether ``pos`` is filled. May depend on the configuration (e.g. EGNN's update_coords)."""
        return False

    @property
    def irreps_out(self) -> str | None:
        """The e3nn irreps string describing ``irreps``, e.g. "128x0e + 32x1o"; None if not used."""
        return None

    @abstractmethod
    def forward(self, graph: GraphBatch) -> BackboneOutput:
        """Process the graph. Must fill exactly the fields the capabilities above declare."""
