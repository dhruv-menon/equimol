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

"""PaiNN with a rank-2 node feature: scalars, vectors and a symmetric traceless tensor."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from equimol.backbones.base import Backbone, BackboneOutput
from equimol.backbones.registry import register
from equimol.graphs.batch import GraphBatch
from equimol.utils import segment_sum


def stf(matrix: Tensor) -> Tensor:
    """Symmetric traceless part of [..., 3, 3]: (A + A^T)/2 - tr(A) I/3."""
    return ((matrix + matrix.mT) / 2
            - matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1)[..., None, None] *
            (torch.eye(3, device=matrix.device, dtype=matrix.dtype) / 3))


def stf_outer(left: Tensor, right: Tensor) -> Tensor:
    """Symmetric traceless outer product of two [..., 3]: (uv^T + vu^T)/2 - (u.v) I/3."""
    return stf(torch.einsum("...i,...j->...ij", left, right))


class PaiNN2Block(nn.Module):
    """Residual message passing and atomwise mixing over scalars, vectors and tensors.

    PaiNN carries s [N, H] and v [N, H, 3]; this adds Q [N, H, 3, 3], symmetric and
    traceless, so the state transforms as (s, R v, R Q R^T) for R in O(3).

    Every coefficient is a learned invariant, and parity decides where each may act:
    s is even, v odd and Q even, since Q is always built from an even quantity -- a
    direction squared, or two odd features multiplied. So STF(n (x) n) and STF(v (x) n)
    may feed Q, Q n and A w may feed v, and ||Q|| and A : B may feed s. The products
    needed to move between ranks are all plain einsums on 3x3 matrices, with no
    Clebsch-Gordan machinery.
    """

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.node_message = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 7 * hidden_dim),
        )
        self.edge_filter = nn.Sequential(
            nn.Linear(edge_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 7 * hidden_dim),
        )
        self.channel_Uv = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.channel_Vv = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.channel_Uq = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.channel_Vq = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.update = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 7 * hidden_dim),
        )

    def message(
        self,
        scalars: Tensor,
        vectors: Tensor,
        tensors: Tensor,
        edge_index: Tensor,
        direction: Tensor,
        edge_features: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Sum scalar [N, H], vector [N, H, 3] and tensor [N, H, 3, 3] residuals at destinations.

        Seven gates per edge, from the source's scalars times the edge filter:

            m0 = a
            m1 = b v_j + c n + d Q_j n
            m2 = e Q_j + f STF(n (x) n) + g STF(v_j (x) n)

        The vector message gains ``d Q_j n`` over PaiNN's, which is the only route by
        which rank 2 reaches the prediction, and the tensor message is built from the
        edge direction and from the source's own vectors.
        """
        src, dst = edge_index
        gates = self.node_message(scalars)[src] * self.edge_filter(edge_features)
        (
            scalar_gate,
            carry_gate,
            direction_gate,
            tensor_vector_gate,
            tensor_carry_gate,
            tensor_direction_gate,
            vector_tensor_gate,
        ) = gates.chunk(7, dim=-1)

        vector_message = (carry_gate[..., None] * vectors[src]
                          + direction_gate[..., None] * direction[:, None]
                          + tensor_vector_gate[..., None] * torch.einsum("ehij,ej->ehi", tensors[src], direction))

        tensor_message = (tensor_carry_gate[..., None, None] * tensors[src]
                          + tensor_direction_gate[..., None, None]
                          * stf_outer(direction[:, None, :], direction[:, None, :])
                          + vector_tensor_gate[..., None, None]
                          * stf_outer(vectors[src], direction[:, None, :]))

        num_nodes = scalars.shape[0]
        delta_scalars = segment_sum(scalar_gate, dst, num_nodes)
        delta_vectors = segment_sum(vector_message.flatten(start_dim=1), dst, num_nodes)
        delta_tensors = segment_sum(tensor_message.flatten(start_dim=1), dst, num_nodes)
        return delta_scalars, delta_vectors.reshape_as(vectors), delta_tensors.reshape_as(tensors)

    def mix(
        self,
        scalars: Tensor,
        vectors: Tensor,
        tensors: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Mix vector and tensor channels, and use their contractions to update scalars.

        With u = U_v v, w = V_v v, A = U_Q Q and B = V_Q Q, the invariants are the dot
        product u . w and the Frobenius product A : B, and the MLP reads [s, ||w||, ||B||_F]:

            ds = alpha + beta (u . w) + gamma (A : B)
            dv = delta u + epsilon A w
            dQ = zeta A + eta STF(u (x) w)

        ``A w`` is PaiNN's vector update with a rank-2 rotation applied, and
        ``STF(u (x) w)`` is the dual of PaiNN's ``u . w``: one contracts two vectors to
        rank 0, the other lifts them to rank 2.
        """
        u = self.channel_Uv(vectors.mT).mT
        w = self.channel_Vv(vectors.mT).mT
        dot = (u * w).sum(dim=-1)

        A = self.channel_Uq(tensors.movedim(1, -1)).movedim(-1, 1)
        B = self.channel_Vq(tensors.movedim(1, -1)).movedim(-1, 1)
        trace = (A * B).sum(dim=(-2, -1))

        euclidean_norm = torch.linalg.vector_norm(w, dim=-1)
        frobenius_norm = torch.linalg.matrix_norm(B, ord="fro")

        gates = self.update(torch.cat((scalars, euclidean_norm, frobenius_norm), dim=-1))
        alpha, beta, gamma, delta, epsilon, zeta, eta = gates.chunk(7, dim=-1)

        delta_scalars = alpha + beta * dot + gamma * trace
        delta_vectors = (
            delta[..., None] * u
            + epsilon[..., None] * torch.einsum("nhij,nhj->nhi", A, w)
        )
        delta_tensors = (
            zeta[..., None, None] * A
            + eta[..., None, None] * stf_outer(u, w)
        )
        return delta_scalars, delta_vectors, delta_tensors

    def forward(
        self,
        scalars: Tensor,
        vectors: Tensor,
        tensors: Tensor,
        edge_index: Tensor,
        direction: Tensor,
        edge_features: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        delta_scalars, delta_vectors, delta_tensors = self.message(
            scalars, vectors, tensors, edge_index, direction, edge_features
        )
        scalars = scalars + delta_scalars
        vectors = vectors + delta_vectors
        tensors = tensors + delta_tensors
        delta_scalars, delta_vectors, delta_tensors = self.mix(scalars, vectors, tensors)
        return scalars + delta_scalars, vectors + delta_vectors, tensors + delta_tensors


@register("painn2")
class PaiNN2(Backbone):
    """Return invariant scalars [N, H] and polar vectors [N, H, 3].

    The rank-2 state is internal: it starts at zero, is built from geometry as the
    layers run, and reaches the output only through the vectors it rotates.
    """

    symmetry = "E3"

    def __init__(self, in_dim: int, edge_dim: int = 0, hidden_dim: int = 128, num_layers: int = 4) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_projection = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(PaiNN2Block(hidden_dim, edge_dim) for _ in range(num_layers))

    @property
    def scalar_dim(self) -> int:
        return self.hidden_dim

    @property
    def vector_dim(self) -> int:
        return self.hidden_dim

    def forward(self, graph: GraphBatch) -> BackboneOutput:
        scalars = self.input_projection(graph.h)
        vectors = scalars.new_zeros((*scalars.shape, 3))
        tensors = scalars.new_zeros((*scalars.shape, 3, 3))
        edge_index = graph.edge_index.long()
        src, dst = edge_index
        relative = graph.x[src] - graph.x[dst]
        distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
        direction = relative / torch.where(distance > 0, distance, 1.0)
        edge_features = distance if graph.edge_attr is None else torch.cat((distance, graph.edge_attr), dim=-1)
        for layer in self.layers:
            scalars, vectors, tensors = layer(scalars, vectors, tensors, edge_index, direction, edge_features)
        return BackboneOutput(scalars=scalars, vectors=vectors)
