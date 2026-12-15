"""Tests for the graph builders in equimol.pipeline.

Contract (from equimol.pipeline.base.GraphBuilder):
    builder(structures: StructureBatch) -> edge_index [2, E] long
    - directed src -> dst over the batch's atoms (global indices), positions from structures.pos
    - never links two structures, no self-loops
    - invariant: the edge set does not change when positions are rotated or translated
"""

import pytest
import torch

from equimol.pipeline import GraphBuilder, KNNBuilder, RadiusBuilder
from equimol.structure import Structure, StructureBatch

pytestmark = pytest.mark.pipeline


def _batch(*positions: list[list[float]]) -> StructureBatch:
    structures = [
        Structure(pos=torch.tensor(p, dtype=torch.float32).reshape(-1, 3), z=torch.full((len(p),), 6))
        for p in positions
    ]
    return StructureBatch.from_structures(structures)


def _line(n: int, spacing: float = 1.0) -> list[list[float]]:
    return [[i * spacing, 0.0, 0.0] for i in range(n)]


def _edges(edge_index: torch.Tensor) -> set[tuple[int, int]]:
    return set(zip(edge_index[0].tolist(), edge_index[1].tolist()))


def _random_rotation() -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    return q * torch.sign(torch.det(q))


def _assert_builder_contract(builder: GraphBuilder, structures: StructureBatch) -> torch.Tensor:
    edge_index = builder(structures)
    assert edge_index.dtype == torch.long
    assert edge_index.ndim == 2 and edge_index.shape[0] == 2
    assert not bool((edge_index[0] == edge_index[1]).any()), "self-loop"
    assert bool((structures.batch[edge_index[0]] == structures.batch[edge_index[1]]).all()), "cross-structure edge"
    return edge_index


# ----- the base class ----------------------------------------------------------------


def test_graph_builder_is_abstract():
    with pytest.raises(TypeError):
        GraphBuilder()


def test_builders_are_modules():
    assert isinstance(KNNBuilder(2), torch.nn.Module)
    assert isinstance(RadiusBuilder(1.0), torch.nn.Module)


# ----- KNNBuilder --------------------------------------------------------------------


def test_knn_builder_each_node_receives_k_edges_from_its_nearest_neighbours():
    # Points at 0, 1, 3, 7 on a line: nearest neighbours are unambiguous.
    structures = _batch([[0, 0, 0], [1, 0, 0], [3, 0, 0], [7, 0, 0]])
    edge_index = _assert_builder_contract(KNNBuilder(1), structures)
    assert _edges(edge_index) == {(1, 0), (0, 1), (1, 2), (2, 3)}  # neighbour -> node
    assert torch.bincount(edge_index[1], minlength=4).tolist() == [1, 1, 1, 1]


def test_knn_builder_stays_within_structures_and_uses_global_indices():
    structures = _batch(_line(4), _line(3))
    edge_index = _assert_builder_contract(KNNBuilder(2), structures)
    assert torch.bincount(edge_index[1], minlength=7).tolist() == [2] * 7
    second = edge_index[:, structures.batch[edge_index[1]] == 1]
    assert set(second.flatten().tolist()) <= {4, 5, 6}


def test_knn_builder_connects_every_pair_in_small_structures():
    structures = _batch(_line(2), _line(1))
    edge_index = _assert_builder_contract(KNNBuilder(5), structures)
    assert _edges(edge_index) == {(0, 1), (1, 0)}


def test_knn_builder_handles_coincident_atoms():
    structures = _batch([[0, 0, 0]] * 3)
    edge_index = _assert_builder_contract(KNNBuilder(1), structures)
    assert edge_index.shape[1] == 3


def test_knn_builder_edges_are_invariant_to_rotation_and_translation():
    torch.manual_seed(0)
    structures = _batch(torch.randn(8, 3).tolist(), torch.randn(5, 3).tolist())
    moved = structures.with_pos(structures.pos @ _random_rotation().T + torch.tensor([3.0, -2.0, 5.0]))
    builder = KNNBuilder(3)
    assert _edges(builder(structures)) == _edges(builder(moved))


def test_knn_builder_follows_with_pos():
    structures = _batch(_line(3))
    builder = KNNBuilder(1)
    moved = structures.with_pos(torch.tensor([[0.0, 0, 0], [10, 0, 0], [0.5, 0, 0]]))
    assert _edges(builder(moved)) != _edges(builder(structures))
    assert (2, 0) in _edges(builder(moved))


@pytest.mark.parametrize("k", [0, -1])
def test_knn_builder_rejects_non_positive_k(k):
    with pytest.raises(ValueError, match="k"):
        KNNBuilder(k)


def test_knn_builder_repr_shows_k():
    assert "k=4" in repr(KNNBuilder(4))


# ----- RadiusBuilder -----------------------------------------------------------------


def test_radius_builder_connects_pairs_within_the_cutoff_both_ways():
    structures = _batch([[0, 0, 0], [1, 0, 0], [3, 0, 0]])
    edge_index = _assert_builder_contract(RadiusBuilder(1.5), structures)
    assert _edges(edge_index) == {(0, 1), (1, 0)}


def test_radius_builder_cutoff_is_inclusive():
    structures = _batch([[0, 0, 0], [2, 0, 0]])
    assert _edges(RadiusBuilder(2.0)(structures)) == {(0, 1), (1, 0)}
    assert _edges(RadiusBuilder(1.999)(structures)) == set()


def test_radius_builder_stays_within_structures():
    # The two structures overlap in space; only within-structure pairs may be connected.
    structures = _batch(_line(2), _line(2))
    edge_index = _assert_builder_contract(RadiusBuilder(5.0), structures)
    assert _edges(edge_index) == {(0, 1), (1, 0), (2, 3), (3, 2)}


def test_radius_builder_edges_are_invariant_to_rotation_and_translation():
    torch.manual_seed(1)
    structures = _batch((3 * torch.randn(10, 3)).tolist())
    moved = structures.with_pos(structures.pos @ _random_rotation().T - 4.0)
    builder = RadiusBuilder(3.0)
    assert _edges(builder(structures)) == _edges(builder(moved))


def test_radius_builder_isolated_nodes_have_no_edges():
    structures = _batch(_line(3, spacing=10.0))
    assert _assert_builder_contract(RadiusBuilder(1.0), structures).shape == (2, 0)


@pytest.mark.parametrize("cutoff", [0.0, -1.0])
def test_radius_builder_rejects_non_positive_cutoff(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        RadiusBuilder(cutoff)


def test_radius_builder_repr_shows_cutoff():
    assert "cutoff=2.5" in repr(RadiusBuilder(2.5))


def _masked_batch(positions: list[list[float]], mask: list[bool]) -> StructureBatch:
    return StructureBatch.from_structures([
        Structure(
            pos=torch.tensor(positions, dtype=torch.float32),
            z=torch.full((len(positions),), 6),
            node_mask=torch.tensor(mask),
        )
    ])


@pytest.mark.parametrize(
    "builder", [KNNBuilder(k=2), RadiusBuilder(cutoff=5.0)], ids=["knn", "radius"]
)
def test_builders_leave_masked_atoms_out_of_the_graph(builder):
    """A placeholder sits at the origin after centring, where it would look like a near neighbour."""
    batch = _masked_batch(_line(5), [True, True, False, True, True])

    edge_index = builder(batch)

    assert 2 not in edge_index.flatten().tolist()


@pytest.mark.parametrize(
    "builder", [KNNBuilder(k=2), RadiusBuilder(cutoff=5.0)], ids=["knn", "radius"]
)
def test_moving_a_masked_atom_does_not_change_the_graph(builder):
    """The placeholder coordinate is arbitrary, so no edge may depend on it."""
    positions = _line(5)
    batch = _masked_batch(positions, [True, True, False, True, True])

    moved = [row[:] for row in positions]
    moved[2] = [100.0, -50.0, 7.0]
    elsewhere = _masked_batch(moved, [True, True, False, True, True])

    assert torch.equal(builder(batch), builder(elsewhere))
