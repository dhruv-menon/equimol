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
    sort: bool = True,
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

    # Sort the output blocks by irrep, and remap each instruction onto its new
    # destination. Irreps.sort() returns p with p[old_block] = new_block, so the tensor
    # product writes the same data into a layout whose identical irreps are adjacent.
    # That layout is what lets the caller declare the following equivariant linear over
    # irreps_out.simplify(): merging adjacent identical blocks leaves the flat element
    # order untouched, so no tensor is permuted at runtime, and one wide block replaces
    # a dozen narrow ones.
    #
    # It is not a free relabelling, though. It permutes the blocks that linear reads
    # while leaving its flat weight the same size, so weights trained against the
    # unsorted layout load without complaint and mean something else. Hence an explicit
    # option, recorded in the checkpoint, rather than an unconditional improvement.

    outputs = o3.Irreps(outputs)
    if sort:
        outputs, permutation, _ = outputs.sort()
        instructions = [
            (in_index, edge_index, permutation[out_index], mode, has_weight)
            for in_index, edge_index, out_index, mode, has_weight in instructions
        ]

    return o3.TensorProduct(
        irreps_in1=irreps_in,
        irreps_in2=irreps_edge,
        irreps_out=outputs,
        instructions=instructions,
        internal_weights=False,
        shared_weights=False,
    )


class RadialMLP(nn.Module):
    """Bias-free MLP with forward variance scaling: the tensor product's edge weights.

    Shapes:
        input: [E, radial_dim] invariant edge features
        output: [E, weight_numel]

    ``o3.TensorProduct`` is normalised on the assumption that its external weights are
    drawn with unit variance; weights a factor g below that scale the message by exactly
    g. A ``nn.Linear`` stack does not meet that assumption, because PyTorch's default
    init draws from U(+/- 1/sqrt(fan_in)), whose standard deviation is 1/sqrt(3 fan_in).

    So this follows NequIP's ScalarMLPFunction instead: weights are drawn from
    U(+/- sqrt(3)), which has unit variance, and each layer scales its weight in the
    forward pass by

        alpha = gain / sqrt(fan_in),    gain = 1 on the first layer, sqrt(2) after,

    which makes the layer variance-preserving (the sqrt(2) is the standard
    rectifier gain, compensating a nonlinearity that discards roughly half the
    input's variance). The MLP therefore passes its *input* scale through to the
    tensor product rather than forcing every edge to unit RMS: a radial feature that
    is small because the distance puts it in the tail of the basis stays small, so
    the distance dependence of the weight amplitude survives.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, depth: int = 1) -> None:
        super().__init__()
        if depth < 0:
            raise ValueError("depth must be non-negative")
        widths = [in_dim, *([hidden_dim] * depth), out_dim]
        self.weights = nn.ParameterList(
            nn.Parameter(torch.empty(fan_out, fan_in))
            for fan_in, fan_out in zip(widths[:-1], widths[1:])
        )
        # gain 1 on the first layer, which has no nonlinearity in front of it.
        self.alphas = [
            (1.0 if index == 0 else math.sqrt(2.0)) / math.sqrt(fan_in)
            for index, fan_in in enumerate(widths[:-1])
        ]
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for weight in self.weights:
            # U(-sqrt(3), sqrt(3)) has variance 1; the forward alpha supplies the scale.
            nn.init.uniform_(weight, -math.sqrt(3.0), math.sqrt(3.0))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        for index, (weight, alpha) in enumerate(zip(self.weights, self.alphas)):
            if index:
                features = F.silu(features)
            features = F.linear(features, weight * alpha)
        return features


class EquivariantRMSNorm(nn.Module):
    """Scale each irrep block to unit RMS, per node, with one learned gain per channel.

    Shapes:
        input, output: [N, irreps.dim]

    For a block of ``mul`` channels of an irrep with ``2l + 1`` components, write the
    node's features as x[u, m]. The statistic is

        s^2 = (1 / (mul (2l + 1))) sum_{u, m} x[u, m]^2,

    a mean of squared irrep norms. Each ||x[u]||^2 is invariant under the irrep's
    action, so s^2 is invariant under rotation and inversion and x -> w[u] x[u, m] / s
    is equivariant.

    The design follows from what must be preserved:
        - RMS, not LayerNorm: subtracting a mean over the 2l + 1 components is not an
          equivariant operation for l > 0 — it adds a fixed vector to an object that is
          supposed to rotate — so nothing is centred here, scalars included.
        - One statistic per block, shared across its channels, so the relative sizes of
          the channels within a block survive; only the block's overall scale is set.
        - Per node, with no running statistics, so nothing crosses between the graphs
          batched together — unlike e3nn's BatchNorm, whose batch statistics would.
        - eps inside the reciprocal square root, so an all-zero block maps to zero with
          a finite gradient rather than to NaN.
    """

    def __init__(self, irreps: o3.Irreps, eps: float = 1e-6) -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.irreps = o3.Irreps(irreps)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(sum(mul for mul, _ in self.irreps)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        normalized = []
        offset = 0
        for (mul, irrep), block in zip(self.irreps, self.irreps.slices()):
            values = features[:, block].reshape(-1, mul, irrep.dim)
            inverse_rms = values.pow(2).mean(dim=(1, 2), keepdim=True).add(self.eps).rsqrt()
            gain = self.weight[offset:offset + mul].reshape(1, mul, 1)
            normalized.append((values * inverse_rms * gain).reshape(features.shape[0], -1))
            offset += mul
        return torch.cat(normalized, dim=-1)


def unreachable_irreps(
    irreps_in: o3.Irreps,
    irreps_edge: o3.Irreps,
    irreps_target: o3.Irreps,
    num_layers: int,
) -> list[o3.Irrep]:
    """Which irreps of ``irreps_target`` no interaction can ever populate.

    A requested irrep that no tensor product pathway and no self-connection reaches
    stays identically zero for every input, and its weights never receive a gradient.
    Asking for "0o" alongside "0e + 1o + 2e" does exactly that: no product of those
    irreps with an even or odd spherical harmonic yields an odd scalar.

    Reachability grows with depth, so it is computed to the configured depth rather
    than from the first layer alone: an irrep absent from layer one may be built from
    one that layer one creates. Each layer reaches

        {ir in target : ir in reachable}                      (the linear self-connection)
        union {ir in target : ir in j (x) e, j in reachable}  (the tensor product)

    which is monotone, so iterating ``num_layers`` times settles it.
    """

    reachable = {irrep for _, irrep in irreps_in}
    for _ in range(num_layers):
        # The self-connection is an o3.Linear, so it carries an irrep only where the
        # layer's input and output representations both hold it.
        grown = {irrep for irrep in reachable if irrep in irreps_target}
        for source in reachable:
            for _, edge in irreps_edge:
                grown.update(product for product in source * edge if product in irreps_target)
        reachable = grown
    return [irrep for _, irrep in irreps_target if irrep not in reachable]


class InvariantNodeMixing(nn.Module):
    """PaiNN's on-node contractions, for l = 1 and every higher order present.

    Shapes:
        input, output: [N, irreps.dim] — the same representation, so the caller can
        add the output to its input.

    Message passing is the only place a NequIP interaction mixes anything, and it mixes
    along edges. This adds the pathway PaiNN has and NequIP does not: one that acts on a
    single node, feeding the magnitude of its own higher-order features back into its
    scalars, and letting those scalars steer the higher-order features in return.

    For each block of ``mul`` channels of an irrep with ``d = 2l + 1`` components, two
    independent channel mixings (``d``-blind, so equivariant) give

        A = W_a(x),   B = W_b(x),

    from which two rotationally invariant quantities per channel follow:

        magnitude[u] = ||B[u]||,    contraction[u] = <A[u], B[u]>.

    e3nn's real irreps act by orthogonal matrices, so the plain sum over the d
    components is the invariant inner product — for l = 2 that is the Frobenius inner
    product of the traceless symmetric tensors the five components encode, and no
    Clebsch-Gordan machinery is needed to form it.

    Only ``magnitude`` joins the node's scalars in the MLP, as in PaiNN. The MLP's
    outputs are a shift on the scalars, a weight on each contraction, and one signed gain
    per higher-order channel:

        scalars     <- shift + P(weight * contraction)
        x_l[u, m]   <- gain_l[u] * A_l[u, m].

    ``contraction`` is deliberately kept out of the MLP's input. It is quadratic in the
    features, so feeding it in makes every coefficient the MLP emits grow with the square
    of the feature scale, and the branch as a whole cubic: once the weights drift upward
    the features, the contractions and the coefficients amplify one another. A run of the
    recommended config diverged at epoch 13 from exactly that loop. Magnitude is
    homogeneous of degree one, so the MLP's input tracks the feature scale linearly and
    the contraction enters only where PaiNN puts it, multiplying an output.

    ``P`` is a bias-free channel mixing from the higher-order channels onto the even
    scalars, standing in for PaiNN's one-to-one ``dot_gate * dot`` where the two blocks
    need not have equal width. It replaces summing every weighted contraction into a
    single number and broadcasting that over the block: that sum grew with the channel
    count rather than staying O(1) per channel, and put the same quadratic quantity in
    every scalar channel. Only even scalar blocks receive it, since both invariants are
    even (a product of two features of equal parity).

    The gains are signed and unbounded, unlike the Gate's, so this branch can amplify a
    higher-order channel as well as damp it, and ``contraction`` carries the sign that
    the magnitude alone discards. ``A`` is reused as the output direction rather than a
    third mixing, which keeps the branch at two channel mixings per block.

    Equivariance holds because every coefficient multiplying an l > 0 feature is
    invariant.
    """

    def __init__(self, irreps: o3.Irreps, hidden_dim: int | None = None, eps: float = 1e-8) -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.irreps = o3.Irreps(irreps)
        self.eps = eps
        self.scalar_blocks = [block for (_, ir), block in zip(self.irreps, self.irreps.slices()) if ir.l == 0]
        self.even_blocks = [
            block for (_, ir), block in zip(self.irreps, self.irreps.slices()) if ir.l == 0 and ir.p == 1
        ]
        self.higher = [
            (mul, ir.dim, block)
            for (mul, ir), block in zip(self.irreps, self.irreps.slices())
            if ir.l > 0
        ]
        scalar_dim = sum(block.stop - block.start for block in self.scalar_blocks)
        higher_mul = sum(mul for mul, _, _ in self.higher)
        if not self.higher or not scalar_dim:
            # Nothing to feed back, or nowhere to feed it: the branch is the identity.
            self.mix_a = self.mix_b = self.update = self.contraction_mix = None
            return

        self.mix_a = nn.ModuleList(nn.Linear(mul, mul, bias=False) for mul, _, _ in self.higher)
        self.mix_b = nn.ModuleList(nn.Linear(mul, mul, bias=False) for mul, _, _ in self.higher)
        width = hidden_dim or scalar_dim
        self.update = nn.Sequential(
            # Invariants in: the scalars themselves, plus a magnitude per higher-order
            # channel. Degree one in the features, so the MLP stays scale-linear.
            nn.Linear(scalar_dim + higher_mul, width),
            nn.SiLU(),
            # Out: a scalar shift, one weight per contraction, one gain per channel.
            nn.Linear(width, scalar_dim + 2 * higher_mul),
        )
        # Default nn.Linear init is uniform(+-1/sqrt(higher_mul)), so the projection keeps
        # the injected contraction O(1) per scalar channel however many channels feed it.
        even_dim = sum(block.stop - block.start for block in self.even_blocks)
        self.contraction_mix = nn.Linear(higher_mul, even_dim, bias=False) if even_dim else None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.update is None:
            return torch.zeros_like(features)
        scalars = torch.cat([features[:, block] for block in self.scalar_blocks], dim=-1)

        directions, magnitudes, contractions = [], [], []
        for index, (mul, dim, block) in enumerate(self.higher):
            values = features[:, block].reshape(-1, mul, dim)
            a = self.mix_a[index](values.mT).mT
            b = self.mix_b[index](values.mT).mT
            # sqrt(sum + eps), not vector_norm: the norm's gradient is undefined where a
            # channel is exactly zero, which l > 0 features are at the first interaction.
            magnitudes.append(b.pow(2).sum(dim=-1).add(self.eps).sqrt())
            contractions.append((a * b).sum(dim=-1))
            directions.append(a)

        invariants = torch.cat([scalars, *magnitudes], dim=-1)
        shift, weights, gains = self.update(invariants).split(
            [scalars.shape[-1], sum(m for m, _, _ in self.higher), sum(m for m, _, _ in self.higher)],
            dim=-1,
        )

        update = torch.zeros_like(features)
        offset = 0
        for block in self.scalar_blocks:
            span = block.stop - block.start
            update[:, block] = shift[:, offset:offset + span]
            offset += span
        # Each contraction is weighted, then mixed onto the even scalars channel by
        # channel rather than reduced to one number and broadcast.
        if self.contraction_mix is not None:
            weighted = self.contraction_mix(weights * torch.cat(contractions, dim=-1))
            offset = 0
            for block in self.even_blocks:
                span = block.stop - block.start
                update[:, block] = update[:, block] + weighted[:, offset:offset + span]
                offset += span

        offset = 0
        for index, (mul, _, block) in enumerate(self.higher):
            gain = gains[:, offset:offset + mul].reshape(-1, mul, 1)
            update[:, block] = (gain * directions[index]).reshape(features.shape[0], -1)
            offset += mul
        return update


GATE_ACTIVATIONS = {"sigmoid": torch.sigmoid, "silu": F.silu}

RADIAL_INITS = ("forward", "legacy")
NORMALIZATIONS = ("rms", "none")
IRREPS_LAYOUTS = ("sorted", "unsorted")
RESIDUALS = ("identity", "none")
NODE_MIXINGS = ("contractions", "none")


class NequIPInteraction(nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_edge: o3.Irreps,
        irreps_target: o3.Irreps,
        radial_dim: int,
        radial_hidden_dim: int,
        radial_init_gain: float = 1.0,
        radial_init: str = "legacy",
        normalization: str = "none",
        gate_activation: str = "sigmoid",
        irreps_layout: str = "sorted",
        residual: str = "none",
        node_mixing: str = "none",
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(residual_scale) or residual_scale <= 0:
            raise ValueError("residual_scale must be finite and positive")
        if node_mixing not in NODE_MIXINGS:
            raise ValueError(f"node_mixing must be one of {NODE_MIXINGS}, got {node_mixing!r}")
        if irreps_layout not in IRREPS_LAYOUTS:
            raise ValueError(f"irreps_layout must be one of {IRREPS_LAYOUTS}, got {irreps_layout!r}")
        if residual not in RESIDUALS:
            raise ValueError(f"residual must be one of {RESIDUALS}, got {residual!r}")
        if not math.isfinite(radial_init_gain) or radial_init_gain <= 0:
            raise ValueError("radial_init_gain must be finite and positive")
        if radial_init not in RADIAL_INITS:
            raise ValueError(f"radial_init must be one of {RADIAL_INITS}, got {radial_init!r}")
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}, got {normalization!r}")
        if gate_activation not in GATE_ACTIVATIONS:
            raise ValueError(
                f"gate_activation must be one of {tuple(GATE_ACTIVATIONS)}, got {gate_activation!r}"
            )
        if radial_init == "forward" and radial_init_gain != 1.0:
            raise ValueError(
                "radial_init_gain only applies to radial_init='legacy': the 'forward' "
                "initialisation already sets the weight scale, and multiplying it by a "
                "hand-tuned gain stacks two corrections for the same thing"
            )

        irreps_scalar = o3.Irreps([(mul, ir) for mul, ir in irreps_target if ir.l == 0])
        irreps_gated = o3.Irreps([(mul, ir) for mul, ir in irreps_target if ir.l > 0])
        irreps_gates = o3.Irreps(f"{irreps_gated.num_irreps}x0e").simplify()

        # Constructs a gated activation
        self.gate = Gate(
            irreps_scalar,
            [F.silu if ir.p == 1 else torch.tanh for _, ir in irreps_scalar],
            irreps_gates,
            [GATE_ACTIVATIONS[gate_activation]] if irreps_gates else [],
            irreps_gated,
        )

        self.input_mix = o3.Linear(irreps_in, irreps_in)
        self.tp = _channelwise_tensor_product(
            irreps_in, irreps_edge, self.gate.irreps_in, sort=irreps_layout == "sorted",
        )
        if radial_init == "forward":
            self.radial = RadialMLP(radial_dim, radial_hidden_dim, self.tp.weight_numel)
        else:
            self.radial = nn.Sequential(
                nn.Linear(radial_dim, radial_hidden_dim),
                nn.SiLU(),
                nn.Linear(radial_hidden_dim, self.tp.weight_numel),
            )
            radial_output = self.radial[-1]
            with torch.no_grad():
                radial_output.weight.mul_(radial_init_gain)
                radial_output.bias.mul_(radial_init_gain)

        # Under the sorted layout identical irreps are adjacent, so simplify() merges
        # them without moving any element: one wide equivariant linear in place of one
        # per pathway, at the same parameter count and the same output distribution.
        irreps_mid = self.tp.irreps_out
        if irreps_layout == "sorted":
            irreps_mid = irreps_mid.simplify()
        self.message_mix = o3.Linear(irreps_mid, self.gate.irreps_in)
        self.self_connection = o3.Linear(irreps_in, self.gate.irreps_in)
        self.norm = (
            EquivariantRMSNorm(self.gate.irreps_in) if normalization == "rms" else None
        )
        # An identity path needs the block to return what it was given. The first
        # interaction cannot: it is handed hidden_dim scalars and must produce the
        # target's l > 0 blocks too, so there is nothing to add them to. From the
        # second on, input and output representations agree and the path is available.
        self.residual = residual == "identity" and irreps_in == self.gate.irreps_out
        # The on-node branch reads and returns the block's own output representation,
        # and its result is always added, since what it produces is an update.
        self.mixing = (
            InvariantNodeMixing(self.gate.irreps_out) if node_mixing == "contractions" else None
        )
        self.residual_scale = residual_scale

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
            updated = states + gate(norm(pre_gate))   [identity residual]
            output = updated + mixing(updated)        [on-node contractions]

        The block is four stages: equivariant message passing along edges, a residual
        update from it, on-node invariant contractions, and a residual update from
        those. Each residual is added exactly once, and the two branches read different
        things — one the neighbourhood, one the node alone — so neither repeats the
        other's work.

        Gate applies SiLU to 0e scalars and one even gate per non-scalar channel
        (shared across that channel's 2l + 1 components).

        The normalisation sits on the sum of the two pathways rather than on either
        alone. Both reasons point there. The gate is the one scale-sensitive step in
        the block — gating scalars far below unit magnitude leave every sigmoid near
        0.5, so the gate passes a constant instead of selecting — and normalising its
        input sets that operating point. And message and self-connection enter the
        residual sum at scales that differ by a factor of several; normalising after
        they meet fixes the block's output scale while leaving their ratio, which is
        what the weights are free to learn, alone.
        """
        src, dst = edge_index
        num_nodes = states.size(0)
        weights = self.radial(radial_input)
        message = self.tp(self.input_mix(states)[src], harmonics, weights)
        pooled = segment_sum(message, dst, num_nodes)
        degree = segment_sum(message.new_ones((dst.numel(), 1)), dst, num_nodes)
        pooled = pooled * degree.clamp_min(1).rsqrt()
        pre_gate = self.message_mix(pooled) + self.self_connection(states)
        if self.norm is not None:
            pre_gate = self.norm(pre_gate)
        gated = self.gate(pre_gate)
        updated = states + self.residual_scale * gated if self.residual else gated
        if self.mixing is not None:
            updated = updated + self.residual_scale * self.mixing(updated)
        return updated


# What a checkpoint written before the radial and normalisation correction was trained
# with. A run recorded none of these keys, so a loader that finds them missing must
# rebuild the old architecture to load its weights strictly.
LEGACY_OPTIONS = {
    "radial_init": "legacy",
    "normalization": "none",
    "gate_activation": "sigmoid",
    "irreps_layout": "unsorted",
    "residual": "none",
    "node_mixing": "none",
    "residual_scale": 1.0,
}


@register("nequip-e3")
class NequIP(Backbone):
    """General implementation of a NequIP-style neural network.

    Options, and what is known about them. The two that change how the model computes
    default to the architecture that trains best so far, which is the earlier one:
    "forward" plus "rms" is scale-correct at initialisation and trained worse, reaching
    denoise_mse 0.746 at epoch 12 against 0.635 for "legacy" with gain 3.0 — one seed,
    96 chains, 12 epochs, which ranks the two but settles nothing about convergence. So
    the scale mismatch it fixes is evidently not what limits this model.

        radial_init: "forward" draws the radial MLP's weights with unit variance and
            scales each layer by gain / sqrt(fan_in) in the forward pass, as NequIP's
            ScalarMLPFunction does, so the weights reaching the tensor product meet the
            unit-variance scale its normalisation assumes. "legacy" is the earlier
            nn.Linear stack, whose default init lands roughly an order of magnitude
            below that; it exists to reload checkpoints trained before the correction,
            and only it accepts ``radial_init_gain``. It is the default.
        normalization: "rms" applies EquivariantRMSNorm to the gate input, which is
            required whenever the radial weights are at their proper scale, since
            unit-variance messages compound through an unnormalised residual stack. It
            normalises every block's output with no bypass, so nothing accumulates
            across layers and the readout can express a node's output magnitude only
            through the gate; that may be why it costs accuracy here. Default "none".
        irreps_layout: "sorted" puts the tensor product's identical output irreps in
            adjacent blocks, so one wide equivariant linear replaces a dozen narrow ones
            at the same parameter count, as official NequIP does. "unsorted" is the
            earlier pathway order; the two layouts give an o3.Linear of identical size
            but read it differently, so a checkpoint must be rebuilt with the layout it
            was trained on.
        residual_scale: a constant on both residual updates. An identity path adds each
            block's update to the stream, so variance accumulates with depth: measured
            over six layers the l = 1 block grows about 1.75x per layer, and the
            gradient norm reaches roughly 100x PaiNN's, which a grad_clip of 1.0 would
            then spend most of training truncating. Scaling the updates by
            1 / sqrt(num_layers) holds the accumulated variance at the scale of one
            block. Only meaningful alongside residual="identity" or node_mixing.
        node_mixing: "contractions" adds the on-node branch described by
            InvariantNodeMixing, which is the pathway PaiNN has and NequIP lacks.
        residual: "identity" adds the block's input to its output wherever the two
            representations agree, which is every interaction after the first. Without
            it the only route from one layer to the next is the learned
            ``self_connection``, so a gate near zero severs the l > 0 stream entirely
            and depth cannot accumulate magnitude; PaiNN, which this model is measured
            against, carries a true identity path for both its scalars and its vectors.
        gate_activation: the nonlinearity on the gating scalars. "sigmoid" is this
            model's default; official NequIP uses "silu" for even-parity gates.

    Deviations from official NequIP (v0.19.2), all deliberate:
        - Messages are divided by sqrt(indegree) per node, where NequIP divides by a
          fixed sqrt(avg_num_neighbors) taken from the dataset. With a k-NN builder the
          indegree is k for every real node, so the two agree up to a constant.
        - The self-connection is a plain o3.Linear. NequIP makes it a tensor product
          with a one-hot species attribute; here residue and atom identity already
          reach the model through ``graph.h``.
        - Radial features come from the GraphPipeline (a Gaussian basis, sequence
          separation, a bonded flag) rather than from a Bessel basis and envelope built
          inside the block.
        - Gating defaults to sigmoid rather than NequIP's SiLU, which ``gate_activation``
          exposes.
    """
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
        radial_init: str = "legacy",
        normalization: str = "none",
        gate_activation: str = "sigmoid",
        irreps_layout: str = "sorted",
        residual: str = "none",
        node_mixing: str = "none",
        residual_scale: float = 1.0,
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

        unreachable = unreachable_irreps(irreps, self.irreps_edge, target, num_layers)
        if unreachable:
            names = ", ".join(str(irrep) for irrep in unreachable)
            raise ValueError(
                f"irreps_target asks for {names}, which no tensor product pathway and no "
                f"self-connection can populate in {num_layers} layers from {irreps} with "
                f"spherical harmonics up to l={max_l}. Those channels would stay zero and "
                f"never receive a gradient. Raise max_l, or add an irrep that couples to them."
            )

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = NequIPInteraction(
                irreps, self.irreps_edge, target, edge_dim + 1, radial_hidden_dim,
                radial_init_gain=radial_init_gain,
                radial_init=radial_init,
                normalization=normalization,
                gate_activation=gate_activation,
                irreps_layout=irreps_layout,
                residual=residual,
                node_mixing=node_mixing,
                residual_scale=residual_scale,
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
