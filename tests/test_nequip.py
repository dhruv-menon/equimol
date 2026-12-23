import pytest
import torch

from equimol.backbones.nequip import NequIP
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
    model = NequIP(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=1)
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
    expected = interaction.gate(interaction.message_mix(pooled) + interaction.self_connection(states))
    torch.testing.assert_close(output, expected)


def test_nequip_radial_gain_only_scales_initial_parameters():
    config = dict(in_dim=5, edge_dim=3, hidden_dim=8, num_layers=2)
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
