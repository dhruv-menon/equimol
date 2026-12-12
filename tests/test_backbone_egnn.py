"""EGNN-specific behaviour.

The shared contract (shapes, symmetry, batching, dtype) is covered for every registered
backbone in test_backbone_conformance.py. This file tests what is particular to EGNN:
the input projection, the update_coords switch and the layer stack.
"""

import pytest
import torch

from equimol.backbones import build
from equimol.backbones.egnn import EGNN
from equimol.graphs import GraphBatch
from equimol.layers.egnn import EGNNLayer

pytestmark = pytest.mark.backbones

IN_DIM = 5
SIZES = (3, 3)


def _graph(in_dim: int = IN_DIM, edge_dim: int = 2, seed: int = 0) -> GraphBatch:
    g = torch.Generator().manual_seed(seed)
    edge_index = torch.tensor([[0, 1, 1, 2, 3, 4, 4, 5], [1, 0, 2, 1, 4, 3, 5, 4]])
    return GraphBatch(
        h=torch.randn(6, in_dim, generator=g),
        x=torch.randn(6, 3, generator=g),
        edge_index=edge_index,
        batch=torch.tensor([0, 0, 0, 1, 1, 1]),
        num_graphs=2,
        edge_attr=torch.randn(edge_index.shape[1], edge_dim, generator=g) if edge_dim else None,
    )


def _egnn(**overrides) -> EGNN:
    torch.manual_seed(0)
    config = {"in_dim": IN_DIM, "edge_dim": 2, "hidden_dim": 8, "num_layers": 2, "message_dim": 8}
    return build("egnn", **{**config, **overrides})


def test_registered_under_egnn():
    assert isinstance(_egnn(), EGNN)


def test_symmetry_is_e3():
    assert EGNN.symmetry == "E3"


def test_scalar_dim_is_hidden_dim():
    assert _egnn(hidden_dim=16).scalar_dim == 16


def test_accepts_any_input_width():
    for in_dim in (1, 5, 21):
        out = _egnn(in_dim=in_dim)(_graph(in_dim=in_dim))
        assert out.scalars.shape == (6, 8)


def test_num_layers_controls_the_stack():
    model = _egnn(num_layers=3)
    assert len(model.layers) == 3
    assert all(isinstance(layer, EGNNLayer) for layer in model.layers)


def test_update_coords_true_moves_positions():
    graph = _graph()
    model = _egnn(update_coords=True)
    out = model(graph)
    assert model.updates_positions is True
    assert out.pos is not None
    assert not torch.allclose(out.pos, graph.x)


def test_update_coords_false_returns_no_positions():
    model = _egnn(update_coords=False)
    assert model.updates_positions is False
    assert model(_graph()).pos is None


def test_update_coords_false_still_updates_scalars():
    graph = _graph()
    out = _egnn(update_coords=False)(graph)
    assert out.scalars.shape == (6, 8)
    assert torch.isfinite(out.scalars).all()


def test_vectors_and_irreps_are_unused():
    model = _egnn()
    out = model(_graph())
    assert model.vector_dim == 0 and model.irreps_out is None
    assert out.vectors is None and out.irreps is None


def test_position_update_is_bounded_by_the_step_size():
    # tanh-bounded weights: one layer moves a node by at most step * (its in-degree).
    graph = _graph()
    step = 0.05
    out = _egnn(num_layers=1, coord_step_size=step)(graph)
    in_degree = torch.bincount(graph.edge_index[1], minlength=6)
    assert ((out.pos - graph.x).norm(dim=-1) <= step * in_degree + 1e-6).all()


def test_isolated_node_keeps_its_position():
    graph = GraphBatch(
        h=torch.randn(3, IN_DIM),
        x=torch.randn(3, 3),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        batch=torch.zeros(3, dtype=torch.long),
        num_graphs=1,
        edge_attr=torch.randn(2, 2),
    )
    out = _egnn()(graph)
    torch.testing.assert_close(out.pos[2], graph.x[2])


def test_gradients_reach_every_layer():
    # The loss must use pos as well: the last layer's coord_mlp only feeds pos, so a
    # scalars-only loss leaves it with no gradient (correctly).
    model = _egnn()
    out = model(_graph())
    (out.scalars.square().sum() + out.pos.square().sum()).backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_works_without_edge_features():
    model = _egnn(edge_dim=0)
    out = model(_graph(edge_dim=0))
    assert out.scalars.shape == (6, 8)


def test_edge_features_change_the_output():
    graph = _graph()
    model = _egnn()
    other = GraphBatch(
        h=graph.h,
        x=graph.x,
        edge_index=graph.edge_index,
        batch=graph.batch,
        num_graphs=graph.num_graphs,
        edge_attr=graph.edge_attr + 1.0,
    )
    assert not torch.allclose(model(graph).scalars, model(other).scalars)


def test_layers_follow_the_update_coords_flag():
    # Not just the output: the layers themselves must leave coordinates alone, or later
    # layers would see moved positions and the scalars would silently differ.
    for flag in (True, False):
        assert all(layer.update_coords is flag for layer in _egnn(update_coords=flag).layers)


def test_coord_step_size_scales_the_displacement():
    graph = _graph()
    small = _egnn(num_layers=1, coord_step_size=0.05)(graph).pos - graph.x
    large = _egnn(num_layers=1, coord_step_size=0.50)(graph).pos - graph.x
    torch.testing.assert_close(large, small * 10.0)


def test_messages_are_aggregated_at_the_destination():
    # One directed edge 0 -> 1: only node 1 receives a message, so only node 1 may move.
    graph = GraphBatch(
        h=torch.randn(2, IN_DIM),
        x=torch.randn(2, 3),
        edge_index=torch.tensor([[0], [1]]),
        batch=torch.zeros(2, dtype=torch.long),
        num_graphs=1,
        edge_attr=torch.randn(1, 2),
    )
    out = _egnn(num_layers=1)(graph)
    torch.testing.assert_close(out.pos[0], graph.x[0])
    assert not torch.allclose(out.pos[1], graph.x[1])
