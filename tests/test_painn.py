import pytest
import torch
from torch import nn

from equimol.backbones.painn import PaiNNBlock

pytestmark = pytest.mark.backbones


def test_painn_message_aggregates_at_destination():
    block = PaiNNBlock(hidden_dim=1, edge_dim=0)
    block.node_message = nn.Linear(1, 3, bias=False)
    block.edge_filter = nn.Linear(1, 3, bias=False)
    with torch.no_grad():
        block.node_message.weight.copy_(torch.tensor([[1.0], [2.0], [3.0]]))
        block.edge_filter.weight.fill_(1.0)
    scalars = torch.tensor([[2.0], [1.0], [4.0], [7.0]])
    vectors = torch.tensor([[[1., 0., 0.]], [[0., 2., 0.]], [[0., 0., 3.]], [[1., 1., 1.]]])
    edges = torch.tensor([[0, 1, 2], [3, 3, 1]])
    directions = torch.eye(3)
    distances = torch.tensor([[1.0], [1.0], [2.0]])

    delta_scalars, delta_vectors = block.message(scalars, vectors, edges, directions, distances)

    torch.testing.assert_close(delta_scalars, torch.tensor([[0.], [8.], [0.], [3.]]))
    expected_vectors = torch.tensor([[[0., 0., 0.]], [[0., 0., 72.]], [[0., 0., 0.]], [[10., 7., 0.]]])
    torch.testing.assert_close(delta_vectors, expected_vectors)


def test_painn_message_returns_node_shaped_zeros_without_edges():
    block = PaiNNBlock(hidden_dim=4, edge_dim=0)
    scalars, vectors = torch.ones(3, 4), torch.ones(3, 4, 3)
    edges = torch.empty((2, 0), dtype=torch.long)

    delta_scalars, delta_vectors = block.message(scalars, vectors, edges, torch.empty(0, 3), torch.empty(0, 1))

    torch.testing.assert_close(delta_scalars, torch.zeros_like(scalars))
    torch.testing.assert_close(delta_vectors, torch.zeros_like(vectors))


def test_painn_mix_preserves_scalar_and_vector_symmetry():
    torch.manual_seed(0)
    block = PaiNNBlock(hidden_dim=4, edge_dim=0)
    scalars, vectors = torch.randn(2, 4), torch.randn(2, 4, 3)
    rotate = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])

    delta_scalars, delta_vectors = block.mix(scalars, vectors)
    rotated_scalars, rotated_vectors = block.mix(scalars, vectors @ rotate.mT)

    assert delta_scalars.shape == scalars.shape
    assert delta_vectors.shape == vectors.shape
    assert delta_vectors.abs().sum() > 0
    torch.testing.assert_close(rotated_scalars, delta_scalars)
    torch.testing.assert_close(rotated_vectors, delta_vectors @ rotate.mT)
