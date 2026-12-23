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

"""E(3)-equivariant NequIP-style backbone."""

from __future__ import annotations

import math

import torch
from e3nn import o3
from e3nn.nn import Gate
from torch import nn
from torch.nn import functional as F

from equimol.backbones.base import Backbone, BackboneOutput
from equimol.backbones.registry import register
from equimol.graphs.batch import GraphBatch
from equimol.utils import segment_sum


def _channelwise_tensor_product(
    irreps_in: o3.Irreps,
    irreps_edge: o3.Irreps,
    irreps_target: o3.Irreps,
) -> o3.TensorProduct:
    """
    Construct an externally weighted, channel-wise equivariant tensor
    product between atomic features and edge spherical harmonics.

    Parameters
    ----------
    irreps_in : o3.Irreps
        Representation of the input atomic features.
        Example: "32x0e + 64x1o".

    irreps_edge : o3.Irreps
        Representation of the edge spherical harmonics.
        Example: "1x0e + 1x1o + 1x2e".

    irreps_target : o3.Irreps
        Desired output representation. Used to filter the permitted
        tensor product pathways by irrep type (angular order and parity),
        rather than multiplicity.
        Example: "32x0e + 32x1o + 32x2e".

    Returns
    -------
    o3.TensorProduct
        Channel-wise tensor product with externally supplied,
        edge-specific weights.

        The intermediate output irreps may differ from irreps_target
        in multiplicity and ordering. A subsequent equivariant linear
        layer can project them into the desired representation.

    Notes
    -----
    Permitted coupling pathways satisfy the Clebsch-Gordan rules:

        |l_in - l_edge| <= l_out <= l_in + l_edge
        p_out = p_in * p_edge

    Channel-wise coupling preserves the multiplicity of the input
    atomic irrep. Different atomic channels are not mixed during
    the tensor product.
    """

    outputs = []       # Intermediate output irrep blocks
    instructions = []  # Permitted tensor product coupling pathways

    # Enumerate input atomic irrep blocks
    # --------------------------------------------------------------
    # Example: "32x0e + 64x1o" gives:
    #   in_index=0, channels=32, source_irrep=0e
    #   in_index=1, channels=64, source_irrep=1o

    for in_index, (channels, source_irrep) in enumerate(irreps_in):

        # Enumerate edge spherical harmonic irrep blocks
        # ----------------------------------------------------------
        # Each atomic irrep is coupled with every edge irrep block.
        # Edge spherical harmonics typically have multiplicity one.

        for edge_index, (_, edge_irrep) in enumerate(irreps_edge):

            # Enumerate permitted output irreps using CG rules
            # ------------------------------------------------------
            # Example: 1o * 1o -> 0e, 1e, 2e.

            for out_irrep in source_irrep * edge_irrep:

                # Retain only desired output irrep types
                # --------------------------------------------------
                # Membership checks angular order and parity,
                # not the requested target multiplicity.

                if out_irrep in irreps_target:

                    # Register the tensor product pathway
                    # ----------------------------------------------
                    # Each instruction specifies:
                    #
                    # in_index     : input atomic irrep block
                    # edge_index   : input edge irrep block
                    # len(outputs) : destination output block
                    # "uvu"        : channel-wise connectivity
                    # True         : enable pathway weights
                    #
                    # "uvu" preserves the atomic channel index u:
                    #
                    #   h[u] (x) Y[v] -> z[u]

                    instructions.append(
                        (
                            in_index, edge_index, len(outputs), "uvu", True,
                        )
                    )

                    # Register the corresponding output irrep
                    # ----------------------------------------------
                    # Preserve the input atomic multiplicity.
                    #
                    # Example:
                    # 64x1o (x) 1x1o -> 64x2e
                    #
                    # Different pathways producing the same irrep
                    # are retained as separate output blocks.

                    outputs.append((channels, out_irrep))

    # Construct the equivariant tensor product
    # --------------------------------------------------------------
    # internal_weights=False:
    #   The tensor product does not own trainable coupling weights.
    #   Weights must be supplied externally by the radial MLP.
    #
    # shared_weights=False:
    #   Each edge receives its own distance-dependent weight vector.
    #
    # During the forward pass:
    #
    #   messages = tp(node_features[src], edge_sh, edge_weights)
    #
    # Expected tensor dimensions:
    #   node_features[src] : (E, irreps_in.dim)
    #   edge_sh            : (E, irreps_edge.dim)
    #   edge_weights       : (E, tp.weight_numel)
    #   messages           : (E, tp.irreps_out.dim)

    return o3.TensorProduct(
        irreps_in1=irreps_in,
        irreps_in2=irreps_edge,
        irreps_out=o3.Irreps(outputs),
        instructions=instructions,
        internal_weights=False,
        shared_weights=False,
    )


class NequIPInteraction(nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_edge: o3.Irreps,
        irreps_target: o3.Irreps,
        radial_dim: int,
        radial_hidden_dim: int,
        radial_init_gain: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(radial_init_gain) or radial_init_gain <= 0:
            raise ValueError("radial_init_gain must be finite and positive")

        irreps_scalar = o3.Irreps([(mul, ir) for mul, ir in irreps_target if ir.l == 0])
        irreps_gated = o3.Irreps([(mul, ir) for mul, ir in irreps_target if ir.l > 0])
        irreps_gates = o3.Irreps(f"{irreps_gated.num_irreps}x0e").simplify()

        # Constructs a gated activation
        self.gate = Gate(
            irreps_scalar,
            [F.silu if ir.p == 1 else torch.tanh for _, ir in irreps_scalar],
            irreps_gates,
            [torch.sigmoid] if irreps_gates else [],
            irreps_gated,
        )

        self.input_mix = o3.Linear(irreps_in, irreps_in)
        self.tp = _channelwise_tensor_product(irreps_in, irreps_edge, self.gate.irreps_in)
        self.radial = nn.Sequential(
            nn.Linear(radial_dim, radial_hidden_dim),
            nn.SiLU(),
            nn.Linear(radial_hidden_dim, self.tp.weight_numel),
        )
        radial_output = self.radial[-1]
        with torch.no_grad():
            radial_output.weight.mul_(radial_init_gain)
            radial_output.bias.mul_(radial_init_gain)
            
        self.message_mix = o3.Linear(self.tp.irreps_out, self.gate.irreps_in)
        self.self_connection = o3.Linear(irreps_in, self.gate.irreps_in)

    def forward(
        self,
        states: torch.Tensor,
        edge_index: torch.Tensor,
        harmonics: torch.Tensor,
        radial_input: torch.Tensor,
    ) -> torch.Tensor:
        """Map [N, D_in] states to [N, gate.irreps_out.dim].

        For each src -> dst:
            weights = radial(radial_input)                        [E, tp.weight_numel]
            message = tp(input_mix(states)[src], harmonics, weights)
            pooled = sum messages at dst / sqrt(max(indegree, 1)) [N, tp.irreps_out.dim]
            pre_gate = message_mix(pooled) + self_connection(states)
            output = gate(pre_gate)

        Gate applies SiLU to 0e scalars and one even sigmoid gate per
        non-scalar channel (shared across that channel's 2l + 1 components).
        """
        src, dst = edge_index
        num_nodes = states.size(0)
        weights = self.radial(radial_input)
        message = self.tp(self.input_mix(states)[src], harmonics, weights)
        pooled = segment_sum(message, dst, num_nodes)
        degree = segment_sum(message.new_ones((dst.numel(), 1)), dst, num_nodes)
        pooled = pooled * degree.clamp_min(1).rsqrt()
        pre_gate = self.message_mix(pooled) + self.self_connection(states)
        return self.gate(pre_gate)


@register("nequip-e3")
class NequIP(Backbone):
    """General implementation of a NequIP-style neural network."""
    symmetry = "E3"

    def __init__(
        self,
        in_dim: int,
        edge_dim: int = 0,
        hidden_dim: int = 128,
        num_layers: int = 4,
        radial_hidden_dim: int = 64,
        max_l: int = 2,
        irreps_target: str | None = None,
        radial_init_gain: float = 1.0,
    ) -> None:
        super().__init__()
        if hidden_dim < 1 or num_layers < 1:
            raise ValueError("hidden_dim and num_layers must be positive")
        if max_l < 0:
            raise ValueError("max_l must be non-negative")
        self.hidden_dim = hidden_dim
        self.irreps_edge = o3.Irreps.spherical_harmonics(max_l)
        self.input_projection = nn.Linear(in_dim, hidden_dim)

        irreps = o3.Irreps(f"{hidden_dim}x0e")
        if not irreps_target:
            vector_dim = max(1, hidden_dim // 4)
            tensor_dim = max(1, hidden_dim // 8)
            irreps_target = f"{hidden_dim}x0e + {vector_dim}x1o + {tensor_dim}x2e"
        target = o3.Irreps(irreps_target).simplify()
        if not target.dim:
            raise ValueError("irreps_target must contain at least one channel")
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = NequIPInteraction(
                irreps, self.irreps_edge, target, edge_dim + 1, radial_hidden_dim,
                radial_init_gain=radial_init_gain,
            )
            self.layers.append(layer)
            irreps = layer.gate.irreps_out
        self._irreps_out = irreps
        blocks = list(zip(irreps, irreps.slices()))
        self._scalar_slices = [block for (_, ir), block in blocks if ir == o3.Irrep("0e")]
        self._vector_slices = [block for (_, ir), block in blocks if ir == o3.Irrep("1o")]

    @property
    def scalar_dim(self) -> int:
        return self._irreps_out.count(o3.Irrep("0e"))

    @property
    def vector_dim(self) -> int:
        return self._irreps_out.count(o3.Irrep("1o"))

    @property
    def irreps_out(self) -> str:
        return str(self._irreps_out)

    def forward(self, graph: GraphBatch) -> BackboneOutput:
        src, dst = graph.edge_index
        relative = graph.x[src] - graph.x[dst]
        distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
        direction = relative / torch.where(distance > 0, distance, 1.0)
        harmonics = o3.spherical_harmonics(
            self.irreps_edge, direction, normalize=False, normalization="component",
        )
        radial_input = distance
        if graph.edge_attr is not None:
            radial_input = torch.cat((distance, graph.edge_attr), dim=-1)

        states = self.input_projection(graph.h)
        for layer in self.layers:
            states = layer(states, graph.edge_index, harmonics, radial_input)

        scalars = states[:, :0]
        if self._scalar_slices:
            scalars = torch.cat([states[:, block] for block in self._scalar_slices], dim=-1)
        vectors = None
        if self._vector_slices:
            vectors = torch.cat([states[:, block] for block in self._vector_slices], dim=-1)
            vectors = vectors.reshape(graph.num_nodes, self.vector_dim, 3)
        return BackboneOutput(scalars=scalars, vectors=vectors, irreps=states)
