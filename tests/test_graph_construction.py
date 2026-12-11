import pytest
import torch

from equimol.graphs import backbone_atom_bond_graph
from equimol.graphs import fully_connected_edges
from equimol.graphs import knn_graph
from equimol.graphs import radius_graph

pytestmark = pytest.mark.graph


def test_fully_connected_edges_shape_without_self_edges():
    edge_index = fully_connected_edges(4)

    assert edge_index.shape == (2, 12)
    assert not torch.any(edge_index[0] == edge_index[1])


def test_fully_connected_edges_respects_batches():
    batch = torch.tensor([0, 0, 0, 1, 1])
    edge_index = fully_connected_edges(5, batch=batch)

    assert edge_index.shape == (2, 8)
    assert torch.all(batch[edge_index[0]] == batch[edge_index[1]])


def test_radius_and_knn_graph_shapes_are_sparse():
    x = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
        ]
    )
    batch = torch.tensor([0, 0, 0, 1, 1])

    radius_edges = radius_graph(x, radius=1.1, batch=batch)
    knn_edges = knn_graph(x, k=1, batch=batch)

    assert radius_edges.shape[0] == 2
    assert knn_edges.shape == (2, 5)
    assert torch.all(batch[radius_edges[0]] == batch[radius_edges[1]])
    assert torch.all(batch[knn_edges[0]] == batch[knn_edges[1]])


def test_backbone_atom_bond_graph_builds_directed_flattened_atom_topology():
    edge_index = backbone_atom_bond_graph(2, directed=True)

    expected = torch.tensor(
        [
            [0, 4, 1, 5, 2, 6, 2, 1, 5, 2, 6, 3, 7, 4],
            [1, 5, 2, 6, 3, 7, 4, 0, 4, 1, 5, 2, 6, 2],
        ]
    )
    assert torch.equal(edge_index, expected)


def test_backbone_atom_bond_graph_supports_undirected_and_loops():
    undirected = backbone_atom_bond_graph(1, directed=False, loop=False)
    directed_loop = backbone_atom_bond_graph(1, directed=True, loop=True)

    assert torch.equal(undirected, torch.tensor([[0, 1, 2], [1, 2, 3]]))
    assert directed_loop.shape == torch.Size([2, 10])
    assert torch.equal(directed_loop[:, -4:], torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]))


def test_backbone_atom_bond_graph_handles_empty_and_invalid_residue_counts():
    edge_index = backbone_atom_bond_graph(0)

    assert edge_index.shape == torch.Size([2, 0])
    assert edge_index.dtype == torch.long

    with pytest.raises(ValueError, match="num_residues"):
        backbone_atom_bond_graph(-1)


def test_knn_graph_handles_coincident_points():
    # Tied distances once made topk skip self, leaving ragged rows and a reshape error.
    edge_index = knn_graph(torch.zeros(3, 3), k=1)
    assert edge_index.shape == (2, 3)
    assert not bool((edge_index[0] == edge_index[1]).any())


def test_knn_graph_caps_k_at_the_graph_size():
    edge_index = knn_graph(torch.randn(3, 3), k=10)
    assert edge_index.shape == (2, 6)  # every ordered pair, no self-loops


def test_knn_graph_single_node_has_no_edges_without_loops():
    assert knn_graph(torch.randn(1, 3), k=2).shape == (2, 0)
    assert knn_graph(torch.randn(1, 3), k=2, loop=True).tolist() == [[0], [0]]


def test_knn_graph_accepts_positions_that_require_grad():
    x = torch.randn(5, 3, requires_grad=True)
    edge_index = knn_graph(x, k=2)
    assert not edge_index.requires_grad
    (x**2).sum().backward()  # x's own graph is untouched
    assert x.grad is not None
