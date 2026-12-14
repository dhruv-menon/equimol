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

"""GraphBatch: the model input a GraphPipeline produces from a StructureBatch."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch

_INT_DTYPES = frozenset({torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64})


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class GraphBatch:
    """A batch of graphs, ready for a message-passing backbone.

    Fields:
        h: [N, F] float, invariant node features.
        x: [N, 3] float, node positions (equivariant).
        edge_index: [2, E] integer, directed edges src -> dst; never links two graphs.
        batch: [N] integer, which graph each node belongs to; non-decreasing.
        num_graphs: number of graphs, including any with no nodes.
        edge_attr: [E, D] float, invariant edge features, or None.
        node_mask: [N] bool, True for real nodes, or None when every node is real.

    A node_mask marks nodes that occupy a row but are not part of the structure: a backbone
    oxygen missing from a residue keeps its slot so the atom-to-residue layout stays regular.
    Such a node must be excluded from any per-graph reduction — a centre of mass, a mean, a loss
    — or its placeholder coordinate moves a quantity it never belonged to.

    Only graph fields live here; training targets belong to the task. Checks are kept cheap
    (shapes, dtypes, index ranges) because a GraphBatch is built every step, and again at
    every sampling step when the graph is rebuilt from new positions.
    """

    h: torch.Tensor
    x: torch.Tensor
    edge_index: torch.Tensor
    batch: torch.Tensor
    num_graphs: int
    edge_attr: torch.Tensor | None = None
    node_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        n = self.num_nodes
        _check(self.h.ndim == 2 and self.h.shape[0] == n, f"h must have shape [{n}, F], got {tuple(self.h.shape)}")
        _check(self.h.is_floating_point(), f"h must be floating point, got {self.h.dtype}")
        _check(self.x.ndim == 2 and self.x.shape[1] == 3, f"x must have shape [N, 3], got {tuple(self.x.shape)}")
        _check(self.x.is_floating_point(), f"x must be floating point, got {self.x.dtype}")

        _check(self.batch.shape == (n,), f"batch must have shape [{n}], got {tuple(self.batch.shape)}")
        _check(self.batch.dtype in _INT_DTYPES, f"batch must be an integer tensor, got {self.batch.dtype}")
        _check(self.num_graphs >= 0, f"num_graphs must be >= 0, got {self.num_graphs}")
        if n:
            _check(
                bool((self.batch >= 0).all()) and int(self.batch.max()) < self.num_graphs,
                f"batch has a graph index outside [0, {self.num_graphs})",
            )
            _check(bool((self.batch[1:] >= self.batch[:-1]).all()), "batch must be non-decreasing")

        edges = self.edge_index
        _check(edges.ndim == 2 and edges.shape[0] == 2, f"edge_index must have shape [2, E], got {tuple(edges.shape)}")
        _check(edges.dtype in _INT_DTYPES, f"edge_index must be an integer tensor, got {edges.dtype}")
        _check(bool(((edges >= 0) & (edges < n)).all()), f"edge_index has a node index outside [0, {n})")
        _check(bool((self.batch[edges[0]] == self.batch[edges[1]]).all()), "edge_index links two graphs")

        if self.edge_attr is not None:
            e = self.num_edges
            _check(
                self.edge_attr.ndim == 2 and self.edge_attr.shape[0] == e,
                f"edge_attr must have shape [{e}, D], got {tuple(self.edge_attr.shape)}",
            )
            _check(self.edge_attr.is_floating_point(), f"edge_attr must be floating point, got {self.edge_attr.dtype}")

        if self.node_mask is not None:
            _check(
                self.node_mask.shape == (n,),
                f"node_mask must have shape [{n}], got {tuple(self.node_mask.shape)}",
            )
            _check(
                self.node_mask.dtype == torch.bool,
                f"node_mask must be a boolean tensor, got {self.node_mask.dtype}",
            )

    @property
    def num_nodes(self) -> int:
        return self.x.shape[0]

    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]

    def to(self, device: torch.device | str) -> GraphBatch:
        """Return a copy with every tensor on ``device``."""
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        return replace(self, **{k: v.to(device) for k, v in values.items() if isinstance(v, torch.Tensor)})
