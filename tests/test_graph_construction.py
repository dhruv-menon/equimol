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


# ----- node_mask: placeholder nodes take no part --------------------------------------------


def test_knn_graph_leaves_masked_nodes_out_of_every_edge():
    x = torch.tensor([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    node_mask = torch.tensor([True, False, True, True])

    edge_index = knn_graph(x, k=2, node_mask=node_mask)

    assert 1 not in edge_index.flatten().tolist()


def test_a_masked_neighbour_does_not_cost_a_real_node_its_slot():
    """Dropping the edge afterwards would leave the node with k-1 real neighbours."""
    x = torch.tensor([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]])
    node_mask = torch.tensor([True, False, True, True, True])

    edge_index = knn_graph(x, k=2, node_mask=node_mask)
    counts = torch.bincount(edge_index[0], minlength=5)

    assert counts.tolist() == [2, 0, 2, 2, 2]  # every real node keeps two real neighbours


def test_knn_graph_without_a_mask_is_unchanged():
    x = torch.randn(6, 3)

    assert torch.equal(knn_graph(x, k=3), knn_graph(x, k=3, node_mask=torch.ones(6, dtype=torch.bool)))


def test_knn_graph_masks_within_each_graph_of_a_batch():
    x = torch.tensor([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [10, 0, 0], [11, 0, 0], [12, 0, 0]])
    batch = torch.tensor([0, 0, 0, 1, 1, 1])
    node_mask = torch.tensor([True, False, True, True, True, False])

    edge_index = knn_graph(x, k=1, batch=batch, node_mask=node_mask)

    present = set(edge_index.flatten().tolist())
    assert present == {0, 2, 3, 4}
    assert torch.all(batch[edge_index[0]] == batch[edge_index[1]])


def test_knn_graph_handles_a_graph_with_one_real_node():
    x = torch.tensor([[0.0, 0, 0], [1, 0, 0]])
    node_mask = torch.tensor([True, False])

    assert knn_graph(x, k=2, node_mask=node_mask).shape == (2, 0)


def test_radius_graph_leaves_masked_nodes_out_of_every_edge():
    x = torch.tensor([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    node_mask = torch.tensor([True, False, True])

    edge_index = radius_graph(x, radius=5.0, node_mask=node_mask)

    assert 1 not in edge_index.flatten().tolist()
    assert edge_index.shape == (2, 2)  # 0 <-> 2, both directions


def test_radius_graph_without_a_mask_is_unchanged():
    x = torch.randn(6, 3)

    assert torch.equal(
        radius_graph(x, radius=1.5), radius_graph(x, radius=1.5, node_mask=torch.ones(6, dtype=torch.bool))
    )
