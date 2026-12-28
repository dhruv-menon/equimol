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

"""PaiNN backbone with l=2 tensor features added.
The vanilla PaiNN maintains two types of node features (scalar & vector)
Here, we introduce a third, the symmetric traceless tensor."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from equimol.backbones.base import Backbone, BackboneOutput
from equimol.backbones.registry import register
from equimol.graphs.batch import GraphBatch
from equimol.utils import segment_sum


# ----- Utility functions for Symmetric Traceless Projections -----
def stf(matrix: Tensor) -> Tensor:
    '''Symmetric traceless projection
    STF(A) = (A + A.T)/2 - tr(A)*I3/3
    '''

    return ((matrix + matrix.mT)/2 
            - matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1)[..., None, None] * 
            (torch.eye(3, device=matrix.device, dtype=matrix.dtype) / 3))


def stf_outer(left: Tensor, right: Tensor) -> Tensor:
    '''Symmetric traceless outer projection
    STF(u x v) = (uv.T + vu.T)/2 - (u.v)I3/3'''
    return stf(torch.einsum("...i,...j->...ij", left, right))


class PaiNN2Block(nn.Module):
    # s ∈ ℝ^{N×H}, v ∈ ℝ^{N×H×3}, Q ∈ ℝ^{N×H×3×3}
    # Q = Qᵀ, tr(Q) = 0
    # (s′, v′, Q′) = (s, Rv, RQRᵀ), R ∈ O(3)

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        # φ: ℝ^H → ℝ^{7H}, W: ℝ^D → ℝ^{7H}
        # U_v, V_v, U_Q, V_Q ∈ ℝ^{H×H}
        # ψ: ℝ^{3H} → ℝ^{7H}
        super().__init__()
        self.node_message = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 7 * hidden_dim),
        )
        self.edge_filter = nn.Sequential(
            nn.Linear(edge_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 7 * hidden_dim)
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
        """Sum scalar [N, H], vector [N, H, 3] and tensor [N, H, 3, 3] residuals at edge destinations."""
        # (j, i) = edge_index[:, k], n_ij = direction[k], z_ij = edge_features[k]
        # (a, b, c, d, e, f, g)_ij = φ(s_j) ⊙ W(z_ij)
        # m⁰_ij = a_ij
        # m¹_ij = b_ij v_j + c_ij n_ij + d_ij Q_j n_ij
        # m²_ij = e_ij Q_j + f_ij STF(n_ij ⊗ n_ij) + g_ij STF(v_j ⊗ n_ij)
        # (Δs_i, Δv_i, ΔQ_i) = Σ_{j∈𝒩(i)} (m⁰_ij, m¹_ij, m²_ij)
        src, dst = edge_index
        gates = self.node_message(scalars)[src] * self.edge_filter(edge_features)

        # --- Generate 7 gates ---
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
                          * stf_outer(vectors[src], direction[:, None, :])
                          )
        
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
        """Mix vector channels & tensor channels and use xyz contracts to update scalars."""
        # u = U_v v, w = V_v v, A = U_Q Q, B = V_Q Q
        # A : B = tr(AᵀB)
        # (α, β, γ, δ, ε, ζ, η) = ψ([s, ‖w‖₂, ‖B‖_F])
        # Δs = α + β (u · w) + γ (A : B)
        # Δv = δ u + ε A w
        # ΔQ = ζ A + η STF(u ⊗ w)
        u = self.channel_Uv(vectors.mT).mT
        v = self.channel_Vv(vectors.mT).mT
        dot = (u * v).sum(dim=-1)

        A = self.channel_Uq(tensors.movedim(1, -1)).movedim(-1, 1)
        B = self.channel_Vq(tensors.movedim(1, -1)).movedim(-1, 1)
        trace = (A * B).sum(dim=(-2, -1))

        euclidean_norm = torch.linalg.vector_norm(v, dim=-1)
        frobenius_norm = torch.linalg.matrix_norm(B, ord="fro")

        gates = self.update(torch.cat((scalars, euclidean_norm, frobenius_norm), dim=-1))
        alpha, beta, gamma, delta, epsilon, zeta, eta = gates.chunk(7, dim=-1)

        delta_scalars = alpha + beta * dot + gamma * trace

        delta_vectors = (
            delta[..., None] * u
            + epsilon[..., None] * torch.einsum("nhij,nhj->nhi", A, v)
        )

        delta_tensors = (
            zeta[..., None, None] * A
            + eta[..., None, None] * stf_outer(u, v)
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
        # X = (s, v, Q)
        # X̃ = X + message(X, edge_index, direction, edge_features)
        # X′ = X̃ + mix(X̃)
        delta_scalars, delta_vectors, delta_tensors = self.message(scalars, vectors, tensors, edge_index, direction, edge_features)
        scalars = scalars + delta_scalars
        vectors = vectors + delta_vectors
        tensors = tensors + delta_tensors
        delta_scalars, delta_vectors, delta_tensors = self.mix(scalars, vectors, tensors)
        return scalars + delta_scalars, vectors + delta_vectors, tensors + delta_tensors

@register("painn2")
class PaiNN2(Backbone):

    symmetry = "E3"
    
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        edge_dim: int,
        num_layers: int,
    ) -> None:
        # P ∈ ℝ^{H×D_in}, b ∈ ℝ^H, L = num_layers
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_projection = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(PaiNN2Block(hidden_dim, edge_dim) for _ in range(num_layers))

    @property
    def scalar_dim(self):
        return self.hidden_dim

    @property
    def vector_dim(self):
        return self.hidden_dim

    def forward(self, graph: GraphBatch) -> BackboneOutput:
        # s_i⁽⁰⁾ = P h_i + b, v_i⁽⁰⁾ = 0, Q_i⁽⁰⁾ = 0
        # X⁽⁰⁾ = (s⁽⁰⁾, v⁽⁰⁾, Q⁽⁰⁾)
        # X⁽ᵏ⁺¹⁾ = PaiNN2Block_k(X⁽ᵏ⁾, edge_index, direction, edge_features)
        # output = (s⁽ᴸ⁾, v⁽ᴸ⁾)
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
