"""Tests for equimol.graphs.GraphBatch, the model input a GraphPipeline produces.

Contract:

    GraphBatch(h [N, F] float, x [N, 3] float, edge_index [2, E] int, batch [N] int,
               num_graphs: int, edge_attr [E, D] float | None = None)

    - Frozen. Invalid input raises ValueError when built.
    - Edges are directed (no symmetry required) and never link two graphs.
    - batch is non-decreasing and indexes [0, num_graphs).
    - to(device) returns a new GraphBatch with every tensor moved.
"""

import pytest
import torch

from equimol.graphs import GraphBatch

pytestmark = pytest.mark.graph_batch


def _fields(**overrides):
    """Two graphs: nodes 0-2 and 3-4, with directed edges inside each."""
    base = {
        "h": torch.randn(5, 4),
        "x": torch.randn(5, 3),
        "edge_index": torch.tensor([[0, 1, 3], [1, 2, 4]]),
        "batch": torch.tensor([0, 0, 0, 1, 1]),
        "num_graphs": 2,
        "edge_attr": torch.randn(3, 2),
    }
    return {**base, **overrides}


def test_graph_batch_holds_its_fields():
    f = _fields()
    g = GraphBatch(**f)
    assert g.num_nodes == 5
    assert g.num_edges == 3
    assert g.num_graphs == 2
    for name in ("h", "x", "edge_index", "batch", "edge_attr"):
        assert getattr(g, name) is f[name]


def test_graph_batch_allows_directed_edges_and_no_edge_attr():
    g = GraphBatch(**_fields(edge_index=torch.tensor([[0], [1]]), edge_attr=None))
    assert g.edge_attr is None
    assert g.num_edges == 1


def test_graph_batch_allows_no_edges():
    g = GraphBatch(**_fields(edge_index=torch.zeros(2, 0, dtype=torch.long), edge_attr=torch.zeros(0, 2)))
    assert g.num_edges == 0


def test_graph_batch_allows_empty_graphs():
    g = GraphBatch(**_fields(batch=torch.tensor([0, 0, 0, 2, 2]), num_graphs=4, edge_index=torch.tensor([[0], [1]]),
                             edge_attr=None))  # fmt: skip
    assert g.num_graphs == 4


def test_graph_batch_allows_a_batch_with_no_nodes():
    g = GraphBatch(
        h=torch.zeros(0, 4),
        x=torch.zeros(0, 3),
        edge_index=torch.zeros(2, 0, dtype=torch.long),
        batch=torch.zeros(0, dtype=torch.long),
        num_graphs=0,
    )
    assert g.num_nodes == 0


def test_graph_batch_is_frozen():
    g = GraphBatch(**_fields())
    with pytest.raises(AttributeError):
        g.x = torch.zeros(5, 3)


def test_graph_batch_to_returns_a_new_batch():
    g = GraphBatch(**_fields())
    moved = g.to("cpu")
    assert moved is not g
    assert moved.num_graphs == 2
    assert torch.equal(moved.x, g.x)


_ACCELERATOR = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None


@pytest.mark.skipif(_ACCELERATOR is None, reason="needs a CUDA or MPS device")
def test_graph_batch_to_moves_every_tensor():
    moved = GraphBatch(**_fields()).to(_ACCELERATOR)
    for name in ("h", "x", "edge_index", "batch", "edge_attr"):
        assert getattr(moved, name).device.type == _ACCELERATOR, name


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"h": torch.randn(4, 4)}, "h must"),  # wrong N
        ({"h": torch.randn(5)}, "h must"),  # not 2-D
        ({"h": torch.ones(5, 4, dtype=torch.long)}, "h must be floating"),
        ({"x": torch.randn(5, 2)}, "x must"),
        ({"x": torch.ones(5, 3, dtype=torch.long)}, "x must be floating"),
        ({"batch": torch.tensor([0, 0, 0, 1])}, "batch must"),  # wrong length
        ({"batch": torch.tensor([0.0, 0, 0, 1, 1])}, "batch must be an integer"),
        ({"batch": torch.tensor([0, 0, 0, 1, 2])}, "outside"),  # >= num_graphs
        ({"batch": torch.tensor([-1, 0, 0, 1, 1])}, "outside"),
        ({"batch": torch.tensor([0, 1, 0, 1, 1]), "edge_index": torch.tensor([[3], [4]]),
          "edge_attr": None}, "non-decreasing"),
        ({"num_graphs": -1}, "num_graphs"),
        ({"edge_index": torch.tensor([0, 1, 3])}, "edge_index must"),  # not [2, E]
        ({"edge_index": torch.tensor([[0.0], [1.0]]), "edge_attr": None}, "edge_index must be an integer"),
        ({"edge_index": torch.tensor([[0], [5]]), "edge_attr": None}, "outside"),
        ({"edge_index": torch.tensor([[0], [-1]]), "edge_attr": None}, "outside"),
        ({"edge_index": torch.tensor([[2], [3]]), "edge_attr": None}, "links two graphs"),
        ({"edge_attr": torch.randn(2, 2)}, "edge_attr must"),  # wrong E
        ({"edge_attr": torch.randn(3)}, "edge_attr must"),  # not 2-D
        ({"edge_attr": torch.ones(3, 2, dtype=torch.long)}, "edge_attr must be floating"),
    ],
)  # fmt: skip
def test_graph_batch_rejects_invalid_fields(overrides, message):
    with pytest.raises(ValueError, match=message):
        GraphBatch(**_fields(**overrides))
