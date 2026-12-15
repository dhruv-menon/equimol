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

"""k-nearest-neighbor graph construction."""

from __future__ import annotations

from typing import Optional

import torch

from .utils import empty_edges


def knn_graph(
    x: torch.Tensor,
    k: int,
    *,
    batch: Optional[torch.Tensor] = None,
    loop: bool = False,
    node_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build directed k-nearest-neighbor edges within each graph.

    Args:
        x: Coordinates with shape ``[N, D]``.
        k: Number of outgoing neighbors per node before optional self-edge
            removal.
        batch: Optional graph id per node with shape ``[N]``.
        loop: Whether a node can choose itself as a neighbor.
        node_mask: Optional ``[N]`` bool marking real nodes. Nodes that are False take no part:
            they neither send nor receive, and are not candidate neighbours, so every real node
            still gets ``k`` real neighbours rather than losing a slot to a placeholder.

    Returns:
        ``edge_index`` with shape ``[2, E]``.

    Complexity:
        ``O(N^2D)`` for this readable implementation.
    """

    if batch is None:
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

    present = batch == batch  # all True, the right shape and device
    if node_mask is not None:
        present = node_mask

    edges = []
    for graph_id in torch.unique(batch, sorted=True):
        nodes = torch.nonzero((batch == graph_id) & present, as_tuple=False).flatten()
        n = nodes.numel()
        if n == 0:
            continue
        pts = x[nodes].detach()  # neighbour choice is not differentiable; don't build a graph
        dist = torch.cdist(pts, pts)
        if not loop:
            # Exclude self before topk: with tied distances (coincident atoms) topk may not
            # return self first, so filtering it out afterwards leaves ragged rows.
            dist.fill_diagonal_(float("inf"))
        local_k = min(k, n if loop else n - 1)
        if local_k == 0:
            continue
        nbr = dist.topk(local_k, largest=False).indices
        row = nodes.repeat_interleave(nbr.size(1))
        col = nodes[nbr.reshape(-1)]
        edges.append(torch.stack([row, col], dim=0))
    return torch.cat(edges, dim=1) if edges else empty_edges(x.device)
