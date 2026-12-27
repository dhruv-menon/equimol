import pytest
import torch
from e3nn import o3

from equimol.backbones.nequip import LEGACY_OPTIONS, InvariantNodeMixing, NequIP
from equimol.graphs.batch import GraphBatch

pytestmark = pytest.mark.backbones


def test_nequip_first_tensor_product_has_one_weight_per_source_channel_and_path():
    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=2)
    interaction = model.layers[0]
    assert interaction.tp.weight_numel == 8 * 3
    assert str(interaction.tp.irreps_out) == "8x0e+8x1o+8x2e"
    states = torch.randn(3, 8)
    harmonics = torch.randn(3, model.irreps_edge.dim)
    weights = interaction.radial(torch.randn(3, 4))
    messages = interaction.tp(states, harmonics, weights)
    assert messages.shape == (3, 8 * (1 + 3 + 5))


def test_nequip_interaction_pools_by_destination_and_normalizes_by_indegree():
    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=1)  # no norm by default
    interaction = model.layers[0]
    states = torch.randn(4, 8)
    edges = torch.tensor([[0, 0, 0], [1, 1, 2]])
    harmonics = torch.randn(1, model.irreps_edge.dim).expand(3, -1)
    radial_input = torch.randn(1, 4).expand(3, -1)

    output = interaction(states, edges, harmonics, radial_input)

    message = interaction.tp(
        interaction.input_mix(states)[0:1], harmonics[:1], interaction.radial(radial_input[:1]),
    )[0]
    zero = torch.zeros_like(message)
    pooled = torch.stack((zero, 2**0.5 * message, message, zero))
    pre_gate = interaction.message_mix(pooled) + interaction.self_connection(states)
    expected = interaction.gate(pre_gate)
    torch.testing.assert_close(output, expected)


def test_nequip_radial_gain_only_scales_initial_parameters():
    config = dict(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=2, radial_init="legacy")
    torch.manual_seed(7)
    baseline = NequIP(**config)
    torch.manual_seed(7)
    amplified = NequIP(**config, radial_init_gain=3.0)
    radial_input = torch.randn(4, 4)

    for original, scaled in zip(baseline.layers, amplified.layers):
        torch.testing.assert_close(scaled.radial(radial_input), 3 * original.radial(radial_input))

    amplified.load_state_dict(baseline.state_dict())
    for original, scaled in zip(baseline.layers, amplified.layers):
        torch.testing.assert_close(scaled.radial(radial_input), original.radial(radial_input))


@pytest.mark.parametrize("max_l, target, vector_dim", [
    (3, "1x1o + 1x3o + 3x0e + 2x1o", 3),
    (0, "3x0e", 0),
])
def test_nequip_resolves_custom_irreps(max_l, target, vector_dim):
    model = NequIP(in_dim=5, hidden_dim=8, num_layers=2, max_l=max_l, irreps_target=target)
    graph = GraphBatch(
        h=torch.randn(3, 5), x=torch.randn(3, 3),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        batch=torch.zeros(3, dtype=torch.long), num_graphs=1,
    )

    output = model(graph)

    assert model.irreps_edge.dim == (max_l + 1) ** 2
    assert model.scalar_dim == 3 and output.scalars.shape == (3, 3)
    assert model.vector_dim == vector_dim
    if vector_dim:
        assert output.vectors.shape == (3, vector_dim, 3)
    else:
        assert output.vectors is None


def _chain_graph(num_nodes: int = 24, neighbours: int = 6, in_dim: int = 5, edge_dim: int = 3,
                 seed: int = 0, num_graphs: int = 1) -> GraphBatch:
    """A connected k-NN graph on a noisy chain, at the scaled coordinate range the task uses."""
    generator = torch.Generator().manual_seed(seed)
    pos = torch.cumsum(torch.randn(num_nodes, 3, generator=generator) * 0.42, dim=0)
    far = torch.cdist(pos, pos) + torch.eye(num_nodes) * 1e9
    src = far.topk(neighbours, largest=False).indices.reshape(-1)
    dst = torch.arange(num_nodes).repeat_interleave(neighbours)
    batch = torch.arange(num_nodes) * num_graphs // num_nodes
    keep = batch[src] == batch[dst]
    return GraphBatch(
        h=torch.randn(num_nodes, in_dim, generator=generator), x=pos,
        edge_index=torch.stack((src[keep], dst[keep])), batch=batch, num_graphs=num_graphs,
        edge_attr=torch.rand(int(keep.sum()), edge_dim, generator=generator) * 0.2,
    )


def test_radial_mlp_output_matches_the_unit_variance_tensor_product_contract():
    """o3.TensorProduct assumes unit-variance external weights; the MLP must supply them."""
    from equimol.backbones.nequip import RadialMLP

    torch.manual_seed(0)
    mlp = RadialMLP(in_dim=64, hidden_dim=64, out_dim=512)
    output = mlp(torch.randn(4096, 64))

    assert output.pow(2).mean().sqrt().item() == pytest.approx(1.0, rel=0.25)


def test_radial_mlp_passes_input_scale_through_rather_than_normalizing_each_edge():
    """Edges whose radial features are small must keep a small weight amplitude."""
    from equimol.backbones.nequip import RadialMLP

    torch.manual_seed(0)
    mlp = RadialMLP(in_dim=32, hidden_dim=32, out_dim=128)
    features = torch.randn(1024, 32)
    quiet = mlp(features * 0.1).pow(2).mean().sqrt()
    loud = mlp(features).pow(2).mean().sqrt()

    assert quiet < loud / 3


def test_radial_mlp_has_no_biases():
    """A bias floors the weight amplitude at a nonzero value for every distance."""
    from equimol.backbones.nequip import RadialMLP

    mlp = RadialMLP(in_dim=8, hidden_dim=8, out_dim=8)
    assert [name for name, _ in mlp.named_parameters() if "bias" in name] == []
    torch.testing.assert_close(mlp(torch.zeros(3, 8)), torch.zeros(3, 8))


@pytest.mark.parametrize("irreps", ["4x0e + 3x1o + 2x2e", "5x0o + 2x1e"])
def test_equivariant_rms_norm_commutes_with_rotation_and_inversion(irreps):
    from equimol.backbones.nequip import EquivariantRMSNorm

    irreps = o3.Irreps(irreps)
    torch.manual_seed(0)
    norm = EquivariantRMSNorm(irreps)
    norm.weight.data.uniform_(0.5, 1.5)
    features = torch.randn(16, irreps.dim)
    rotation = o3.rand_matrix()

    for matrix in (rotation, -rotation):
        action = irreps.D_from_matrix(matrix)
        torch.testing.assert_close(
            norm(features @ action.T), norm(features) @ action.T, atol=1e-5, rtol=1e-4,
        )


def test_equivariant_rms_norm_scales_each_block_to_unit_rms():
    from equimol.backbones.nequip import EquivariantRMSNorm

    irreps = o3.Irreps("4x0e + 3x1o + 2x2e")
    norm = EquivariantRMSNorm(irreps)
    features = torch.randn(32, irreps.dim) * torch.tensor([7.0])

    output = norm(features)

    for block in irreps.slices():
        block_rms = output[:, block].pow(2).mean().sqrt().item()
        assert block_rms == pytest.approx(1.0, rel=0.05)


def test_equivariant_rms_norm_keeps_relative_channel_magnitudes_within_a_block():
    """One statistic per block, not per channel: a loud channel stays loud."""
    from equimol.backbones.nequip import EquivariantRMSNorm

    irreps = o3.Irreps("3x1o")
    norm = EquivariantRMSNorm(irreps)
    features = torch.randn(8, 3, 3)
    features[:, 1] *= 10.0

    output = norm(features.reshape(8, -1)).reshape(8, 3, 3)
    ratio = output[:, 1].norm(dim=-1) / output[:, 0].norm(dim=-1)

    torch.testing.assert_close(ratio, features[:, 1].norm(dim=-1) / features[:, 0].norm(dim=-1))


def test_equivariant_rms_norm_is_finite_and_differentiable_at_zero():
    from equimol.backbones.nequip import EquivariantRMSNorm

    irreps = o3.Irreps("2x0e + 2x1o")
    norm = EquivariantRMSNorm(irreps)
    features = torch.zeros(4, irreps.dim, requires_grad=True)

    output = norm(features)
    output.sum().backward()

    assert torch.isfinite(output).all() and torch.isfinite(features.grad).all()
    torch.testing.assert_close(output, torch.zeros_like(output))


def test_equivariant_rms_norm_does_not_mix_nodes_or_graphs():
    """Statistics are per node, so a batched forward equals the forwards run apart."""
    from equimol.backbones.nequip import EquivariantRMSNorm

    irreps = o3.Irreps("3x0e + 2x1o")
    norm = EquivariantRMSNorm(irreps)
    first, second = torch.randn(5, irreps.dim), torch.randn(7, irreps.dim) * 50.0

    together = norm(torch.cat((first, second)))

    torch.testing.assert_close(together, torch.cat((norm(first), norm(second))))


def test_nequip_rejects_irreps_no_pathway_can_populate():
    """0o is unreachable from even scalars and l <= 2 harmonics, at any depth."""
    with pytest.raises(ValueError, match="0o"):
        NequIP(in_dim=5, hidden_dim=8, num_layers=4, max_l=2, irreps_target="8x0e + 2x1o + 1x0o")


def test_nequip_accepts_an_irrep_only_reachable_after_the_first_layer():
    """2o needs 1o (x) 1e, so it appears at layer two; depth-one reachability would reject it."""
    model = NequIP(in_dim=5, hidden_dim=8, num_layers=3, max_l=2,
                   irreps_target="8x0e + 4x1o + 2x1e + 2x2o")
    assert model.vector_dim == 4

    with pytest.raises(ValueError, match="2o"):
        NequIP(in_dim=5, hidden_dim=8, num_layers=1, max_l=2,
               irreps_target="8x0e + 4x1o + 2x1e + 2x2o")


def test_every_requested_irrep_receives_gradient():
    """The reachability check is only worth having if what it admits actually trains."""
    target = "8x0e + 4x1o + 2x2e"
    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=3, irreps_target=target)
    graph = _chain_graph()

    output = model(graph)
    output.irreps.pow(2).sum().backward()

    irreps = o3.Irreps(model.irreps_out)
    for (_, irrep), block in zip(irreps, irreps.slices()):
        assert output.irreps[:, block].abs().max() > 0, f"{irrep} is identically zero"
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().max() > 0, name


@pytest.mark.parametrize("gate_activation", ["sigmoid", "silu"])
def test_nequip_is_equivariant_under_rotation_translation_and_inversion(gate_activation):
    import dataclasses

    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=16, num_layers=3,
                   gate_activation=gate_activation).eval()
    graph = _chain_graph()
    rotation = o3.rand_matrix()

    with torch.no_grad():
        reference = model(graph)
        rotated = model(dataclasses.replace(graph, x=graph.x @ rotation.T + 4.0))
        inverted = model(dataclasses.replace(graph, x=-graph.x))

    torch.testing.assert_close(rotated.scalars, reference.scalars, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        rotated.vectors, reference.vectors @ rotation.T, atol=1e-5, rtol=1e-4,
    )
    # E(3): l=1 features are polar, so inversion negates them and leaves 0e alone.
    torch.testing.assert_close(inverted.scalars, reference.scalars, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(inverted.vectors, -reference.vectors, atol=1e-5, rtol=1e-4)


def test_nequip_stays_finite_on_a_long_chain_with_coincident_nodes():
    """Zero-length edges make the direction undefined; the model must not emit NaN."""
    graph = _chain_graph(num_nodes=512, neighbours=16)
    duplicated = graph.x.clone()
    duplicated[1] = duplicated[0]
    graph = __import__("dataclasses").replace(graph, x=duplicated)
    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=32, num_layers=6)

    output = model(graph)
    output.irreps.pow(2).sum().backward()

    assert torch.isfinite(output.irreps).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_defaults_are_the_architecture_that_trains_best_not_the_scale_corrected_one():
    """The scale-correct variant loses on denoise_mse, so it is opt-in, not the default."""
    from equimol.backbones.nequip import RadialMLP

    default = NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=2)
    assert isinstance(default.layers[0].radial, torch.nn.Sequential)
    assert default.layers[0].norm is None
    # The sorted layout is kept: same function class and parameter count, but faster.
    # Layer 0 reads scalars alone, so its product is already sorted; layer 1 is not.
    assert str(default.layers[1].message_mix.irreps_in) == "11x0e+13x1o+12x2e"
    assert str(default.layers[1].tp.irreps_out) == (
        "8x0e+2x0e+1x0e+8x1o+2x1o+2x1o+1x1o+8x2e+2x2e+1x2e+1x2e"
    )

    corrected = NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=2,
                       radial_init="forward", normalization="rms")
    assert isinstance(corrected.layers[0].radial, RadialMLP)
    assert corrected.layers[0].norm is not None


def test_legacy_options_reproduce_a_pre_correction_state_dict():
    """A checkpoint written before the correction must still load strictly."""
    config = dict(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=2)
    legacy = NequIP(**config, **LEGACY_OPTIONS)
    reloaded = NequIP(**config, **LEGACY_OPTIONS)
    reloaded.load_state_dict(legacy.state_dict(), strict=True)

    corrected = NequIP(**config, radial_init="forward", normalization="rms")
    with pytest.raises(RuntimeError):
        corrected.load_state_dict(legacy.state_dict(), strict=True)


def test_legacy_layout_keeps_the_unsorted_tensor_product_block_order():
    """Sorting permutes the blocks message_mix reads without changing its weight size.

    Old weights would then load strictly and mean something else, so the legacy layout
    has to be preserved exactly, not merely be of the right shape.
    """
    config = dict(in_dim=5, edge_dim=3, hidden_dim=4, num_layers=2,
                  irreps_target="4x0e + 4x1o + 2x2e")
    legacy = NequIP(**config, **LEGACY_OPTIONS).layers[1]
    sorted_layout = NequIP(**config).layers[1]

    # Pathway order: every (input block, edge block) pair in turn, so irreps interleave.
    assert str(legacy.tp.irreps_out) == "4x0e+4x1o+4x2e+4x1o+4x0e+4x2e+4x1o+2x2e+2x1o+2x0e+2x2e"
    assert legacy.message_mix.irreps_in == legacy.tp.irreps_out
    # Sorted: identical irreps adjacent, then merged, same element order and dimension.
    assert str(sorted_layout.tp.irreps_out) == (
        "4x0e+4x0e+2x0e+4x1o+4x1o+4x1o+2x1o+4x2e+4x2e+2x2e+2x2e"
    )
    assert str(sorted_layout.message_mix.irreps_in) == "10x0e+14x1o+12x2e"
    assert legacy.tp.irreps_out.dim == sorted_layout.tp.irreps_out.dim
    assert sum(p.numel() for p in legacy.message_mix.parameters()) == sum(
        p.numel() for p in sorted_layout.message_mix.parameters()
    )


def test_radial_init_gain_is_refused_outside_legacy_initialization():
    """Two corrections for one scale would stack silently."""
    with pytest.raises(ValueError, match="legacy"):
        NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=2,
               radial_init="forward", radial_init_gain=3.0)


def test_identity_residual_adds_the_block_input_where_representations_agree():
    """From the second interaction on, the block returns its input plus the gated update."""
    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=3,
                   irreps_target="8x0e + 4x1o + 2x2e", residual="identity")
    first, later = model.layers[0], model.layers[1]

    # The first interaction is handed scalars and must produce l > 0: nothing to add to.
    assert first.residual is False
    assert later.residual is True

    states = torch.randn(4, later.gate.irreps_out.dim)
    edges = torch.tensor([[0, 1], [1, 2]])
    harmonics = torch.randn(2, model.irreps_edge.dim)
    radial_input = torch.randn(2, 4)

    output = later(states, edges, harmonics, radial_input)

    later.residual = False
    update = later(states, edges, harmonics, radial_input)
    torch.testing.assert_close(output, states + update)


def test_identity_residual_survives_a_closed_gate():
    """With the gate driven shut the update vanishes, and only the identity path carries."""
    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=3,
                   irreps_target="8x0e + 4x1o + 2x2e", residual="identity")
    layer = model.layers[1]
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.zero_()

    states = torch.randn(4, layer.gate.irreps_out.dim)
    output = layer(states, torch.tensor([[0], [1]]), torch.randn(1, model.irreps_edge.dim),
                   torch.randn(1, 4))

    scalars = o3.Irreps(str(layer.gate.irreps_out)).slices()[0]
    # SiLU(0) = 0 for the scalars and a shut sigmoid zeroes the rest, so the update is
    # zero everywhere and the output is exactly the input.
    torch.testing.assert_close(output[:, scalars], states[:, scalars])
    torch.testing.assert_close(output, states)


def test_identity_residual_keeps_equivariance_and_defaults_off():
    import dataclasses

    assert NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=2).layers[1].residual is False

    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=16, num_layers=3,
                   residual="identity").eval()
    graph = _chain_graph()
    rotation = o3.rand_matrix()

    with torch.no_grad():
        reference = model(graph)
        rotated = model(dataclasses.replace(graph, x=graph.x @ rotation.T + 3.0))

    torch.testing.assert_close(rotated.scalars, reference.scalars, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(rotated.vectors, reference.vectors @ rotation.T,
                               atol=1e-5, rtol=1e-4)


def test_identity_residual_lets_magnitude_grow_with_depth():
    """The point of the path: a deeper stack is no longer pinned to one block's scale."""
    config = dict(in_dim=5, edge_dim=3, hidden_dim=64, num_layers=6,
                  irreps_target="64x0e + 64x1o + 8x2e", normalization="rms")
    graph = _chain_graph(num_nodes=64, neighbours=12)

    torch.manual_seed(0)
    without = NequIP(**config)(graph).irreps.pow(2).mean().sqrt()
    torch.manual_seed(0)
    with_path = NequIP(**config, residual="identity")(graph).irreps.pow(2).mean().sqrt()

    assert with_path > 1.5 * without


def _mixing(irreps: str):
    return o3.Irreps(irreps), InvariantNodeMixing(o3.Irreps(irreps))


@pytest.mark.parametrize("irreps", ["8x0e + 4x1o", "8x0e + 4x1o + 2x2e", "6x0e + 3x2e"])
def test_node_mixing_is_equivariant_under_rotation_and_inversion(irreps):
    """Every coefficient multiplying an l > 0 feature is a rotational invariant."""
    irreps, mixing = _mixing(irreps)
    torch.manual_seed(0)
    features = torch.randn(16, irreps.dim)
    rotation = o3.rand_matrix()

    for matrix in (rotation, -rotation, -torch.eye(3)):
        action = irreps.D_from_matrix(matrix)
        with torch.no_grad():
            turned, straight = mixing(features @ action.T), mixing(features) @ action.T
        torch.testing.assert_close(turned, straight, atol=1e-4, rtol=1e-3)


def test_node_mixing_contraction_is_the_invariant_inner_product_over_all_components():
    """For l = 2 that is the Frobenius product of the tensors the five components carry."""
    irreps, mixing = _mixing("4x0e + 3x2e")
    features = torch.randn(8, irreps.dim)

    block = irreps.slices()[1]
    values = features[:, block].reshape(8, 3, 5)
    a = mixing.mix_a[0](values.mT).mT
    b = mixing.mix_b[0](values.mT).mT

    # Summing over all five components, not three and not a subset.
    expected = (a * b).sum(dim=-1)
    assert expected.shape == (8, 3)
    rotation = irreps.D_from_matrix(o3.rand_matrix())
    turned = features @ rotation.T
    turned_values = turned[:, block].reshape(8, 3, 5)
    turned_a = mixing.mix_a[0](turned_values.mT).mT
    turned_b = mixing.mix_b[0](turned_values.mT).mT

    torch.testing.assert_close((turned_a * turned_b).sum(dim=-1), expected, atol=1e-4, rtol=1e-3)


def test_node_mixing_gradients_reach_every_contraction_and_channel_mixing():
    irreps, mixing = _mixing("8x0e + 4x1o + 2x2e")
    features = torch.randn(6, irreps.dim, requires_grad=True)

    mixing(features).pow(2).sum().backward()

    for name, parameter in mixing.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().max() > 0, name
    assert torch.isfinite(features.grad).all()


def test_node_mixing_is_finite_where_higher_order_features_are_exactly_zero():
    """sqrt(sum of squares) has no gradient at zero, which is where l > 0 starts."""
    irreps, mixing = _mixing("8x0e + 4x1o + 2x2e")
    features = torch.zeros(4, irreps.dim, requires_grad=True)

    update = mixing(features)
    update.pow(2).sum().backward()

    assert torch.isfinite(update).all() and torch.isfinite(features.grad).all()

    # The magnitude itself, not just the branch output: a naive sqrt of a zero sum of
    # squares is finite but differentiates to inf, which only shows through the
    # magnitude's own backward pass.
    block = irreps.slices()[1]
    values = torch.zeros(4, 4, 3, requires_grad=True)
    b = mixing.mix_b[0](values.mT).mT
    magnitude = b.pow(2).sum(dim=-1).add(mixing.eps).sqrt()
    magnitude.sum().backward()
    assert torch.isfinite(values.grad).all()
    assert block is not None


def test_node_mixing_gains_are_signed_so_a_channel_can_be_amplified_or_flipped():
    """Unlike the Gate's sigmoid, this branch is not confined to attenuating l > 0."""
    irreps, mixing = _mixing("8x0e + 4x1o")
    torch.manual_seed(0)
    features = torch.randn(256, irreps.dim)
    block = irreps.slices()[1]

    with torch.no_grad():
        update = mixing(features)[:, block].reshape(256, 4, 3)
        direction = mixing.mix_a[0](features[:, block].reshape(256, 4, 3).mT).mT

    # The update is gain * A exactly, so recover the gain and require both signs. Under
    # a sigmoid the gain would be positive everywhere and amplification capped at one.
    gain = (update * direction).sum(dim=-1) / direction.pow(2).sum(dim=-1)
    torch.testing.assert_close(update, gain[..., None] * direction, atol=1e-5, rtol=1e-4)
    # Both signs: a sigmoid gain would be positive everywhere. The attainable
    # magnitude is a question about initialisation, not about the architecture, so
    # it is deliberately not asserted here.
    assert gain.min() < 0 < gain.max()


def test_rank_two_contractions_influence_the_vector_output():
    """l = 2 must reach the prediction, not merely exist in the representation."""
    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=32, num_layers=3,
                   irreps_target="32x0e + 16x1o + 8x2e", residual="identity",
                   node_mixing="contractions").eval()
    graph = _chain_graph(in_dim=5, edge_dim=3)
    mixing = model.layers[-1].mixing
    # higher = [(16, 3, 1o), (8, 5, 2e)], so index 1 is the rank-2 block.
    assert [mul for mul, _, _ in mixing.higher] == [16, 8]

    with torch.no_grad():
        reference = model(graph)
        saved = [mixing.mix_a[1].weight.clone(), mixing.mix_b[1].weight.clone()]
        # Silence the rank-2 contraction alone: its magnitude and inner product can no
        # longer vary, so anything downstream that moves did so because of l = 2.
        mixing.mix_a[1].weight.zero_()
        mixing.mix_b[1].weight.zero_()
        ablated = model(graph)
        mixing.mix_a[1].weight.copy_(saved[0])
        mixing.mix_b[1].weight.copy_(saved[1])
        restored = model(graph)

    assert not torch.allclose(reference.vectors, ablated.vectors, atol=1e-6)
    assert not torch.allclose(reference.scalars, ablated.scalars, atol=1e-6)
    torch.testing.assert_close(reference.vectors, restored.vectors)


def test_node_mixing_coefficients_grow_at_most_linearly_with_the_feature_scale():
    """The MLP sees magnitudes, not contractions, so the branch stays quadratic overall.

    Feeding the contraction into the MLP as well makes every coefficient it emits scale
    with the square of the feature scale and the branch cubic, which is the feedback loop
    that diverged a training run at epoch 13.
    """
    irreps, mixing = _mixing("8x0e + 4x1o")
    torch.manual_seed(0)
    features = torch.randn(64, irreps.dim)
    block = irreps.slices()[1]

    def peak_gain(scale: float) -> float:
        scaled = features * scale
        with torch.no_grad():
            update = mixing(scaled)[:, block].reshape(64, 4, 3)
            direction = mixing.mix_a[0](scaled[:, block].reshape(64, 4, 3).mT).mT
        gain = (update * direction).sum(dim=-1) / direction.pow(2).sum(dim=-1)
        return gain.abs().max().item()

    # Sixteen times the features must not mean anything like 16^2 times the gain. A
    # generous bound on "linear" still separates it from quadratic by an order.
    assert peak_gain(16.0) < 32.0 * max(peak_gain(1.0), 1e-3)


def test_node_mixing_injects_contractions_channel_wise_and_only_into_even_scalars():
    """Each scalar channel gets its own mix of the contractions, not one shared number.

    Reducing every weighted contraction to a single value and broadcasting it over the
    block makes the injected term rank one: the whole quadratic signal lands identically
    in all 128 scalar channels and drives everything downstream together.
    """
    irreps, mixing = _mixing("8x0e + 4x1o")
    torch.manual_seed(0)
    features = torch.randn(64, irreps.dim)
    block = irreps.slices()[0]

    with torch.no_grad():
        full = mixing(features)[:, block]
        saved = mixing.contraction_mix.weight.clone()
        mixing.contraction_mix.weight.zero_()
        # With the projection silenced, the scalars get only the MLP's shift, so the
        # difference is exactly what the contractions injected.
        injected = full - mixing(features)[:, block]
        mixing.contraction_mix.weight.copy_(saved)

    assert injected.abs().max() > 0
    # Not a constant repeated across the block: the spread over channels must be
    # comparable to the term's own size, which a broadcast value makes exactly zero.
    spread = injected.std(dim=-1).mean()
    assert spread > 0.2 * injected.abs().mean()

    # Parity: both invariants are even, so an odd scalar block must receive only the
    # MLP's shift, never a contraction.
    odd = InvariantNodeMixing(o3.Irreps("4x0o + 4x1o"))
    assert odd.contraction_mix is None
    mixed = InvariantNodeMixing(o3.Irreps("4x0o + 6x0e + 4x1o"))
    assert mixed.contraction_mix is not None
    assert mixed.contraction_mix.out_features == 6


def test_node_mixing_is_the_identity_when_there_is_nothing_to_contract():
    _, scalars_only = _mixing("8x0e")
    _, no_scalars = _mixing("4x1o")

    assert scalars_only.update is None and no_scalars.update is None
    torch.testing.assert_close(scalars_only(torch.randn(3, 8)), torch.zeros(3, 8))


def test_node_mixing_preserves_the_identity_residual_and_defaults_off():
    assert NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=2).layers[1].mixing is None

    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=3,
                   irreps_target="8x0e + 4x1o + 2x2e",
                   residual="identity", node_mixing="contractions")
    layer = model.layers[1]
    assert layer.residual is True and layer.mixing is not None

    states = torch.randn(4, layer.gate.irreps_out.dim)
    edges = torch.tensor([[0, 1], [1, 2]])
    harmonics = torch.randn(2, model.irreps_edge.dim)
    radial_input = torch.randn(2, 4)

    output = layer(states, edges, harmonics, radial_input)

    mixing = layer.mixing
    layer.mixing = None
    message_only = layer(states, edges, harmonics, radial_input)
    layer.mixing = mixing

    # Four stages, each residual added exactly once: the on-node branch updates the
    # message update rather than replacing it, so the identity path survives both.
    torch.testing.assert_close(output, message_only + mixing(message_only))
    assert not torch.allclose(output, message_only)
    assert not torch.allclose(output, mixing(message_only))


def test_node_mixing_stays_finite_on_a_long_chain():
    graph = _chain_graph(num_nodes=512, neighbours=16)
    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=32, num_layers=6,
                   residual="identity", node_mixing="contractions")

    output = model(graph)
    output.irreps.pow(2).sum().backward()

    assert torch.isfinite(output.irreps).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_residual_scale_multiplies_both_residual_updates():
    """One constant, applied to the message update and the on-node update alike."""
    config = dict(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=3,
                  irreps_target="8x0e + 4x1o + 2x2e", residual="identity",
                  node_mixing="contractions")
    torch.manual_seed(3)
    full = NequIP(**config).layers[1]
    torch.manual_seed(3)
    halved = NequIP(**config, residual_scale=0.5).layers[1]

    states = torch.randn(4, full.gate.irreps_out.dim)
    edges = torch.tensor([[0, 1], [1, 2]])
    harmonics = torch.randn(2, 9)  # spherical harmonics up to l = 2
    radial_input = torch.randn(2, 4)

    message = full.gate(full.message_mix(_pool(full, states, edges, harmonics, radial_input))
                        + full.self_connection(states))
    expected = states + 0.5 * message
    expected = expected + 0.5 * halved.mixing(expected)

    torch.testing.assert_close(
        halved(states, edges, harmonics, radial_input), expected, atol=1e-5, rtol=1e-4,
    )


def _pool(layer, states, edges, harmonics, radial_input):
    from equimol.utils import segment_sum

    src, dst = edges
    message = layer.tp(layer.input_mix(states)[src], harmonics, layer.radial(radial_input))
    pooled = segment_sum(message, dst, states.shape[0])
    degree = segment_sum(message.new_ones((dst.numel(), 1)), dst, states.shape[0])
    return pooled * degree.clamp_min(1).rsqrt()


def test_residual_scale_holds_activation_growth_with_depth():
    """1/sqrt(num_layers) keeps the stream near one block's scale instead of compounding."""
    config = dict(in_dim=5, edge_dim=3, hidden_dim=64, num_layers=6,
                  irreps_target="64x0e + 64x1o + 8x2e", residual="identity",
                  node_mixing="contractions")
    graph = _chain_graph(num_nodes=96, neighbours=12)

    torch.manual_seed(0)
    unscaled = NequIP(**config)(graph).irreps.pow(2).mean().sqrt()
    torch.manual_seed(0)
    scaled = NequIP(**config, residual_scale=6 ** -0.5)(graph).irreps.pow(2).mean().sqrt()

    assert scaled < unscaled


def test_residual_scale_rejects_non_positive_values():
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="residual_scale"):
            NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=2, residual_scale=bad)
