"""Tests for the node and edge featurizers in equimol.pipeline.

Contract (from equimol.pipeline.base):
    NodeFeaturizer(structures) -> h [N, out_dim];  EdgeFeaturizer(structures, edge_index) -> [E, out_dim]
    - floats in the dtype of structures.pos
    - row k of an edge feature describes edge_index[:, k]
    - invariant to rotating and translating structures.pos
"""

import math

import math

import pytest
import torch

from equimol.pipeline import (
    BackboneBondDistance,
    DistanceRBF,
    EdgeFeaturizer,
    NodeFeaturizer,
    ResidueTypeOneHot,
    SequenceSeparation,
)
from equimol.structure import ATOM_NAMES, RESIDUE_TYPES, Structure, StructureBatch

pytestmark = pytest.mark.pipeline

CA = ATOM_NAMES.index("CA")


def _protein(residue_index, residue_type=None, chain_id=None, pos=None, dtype=torch.float32) -> Structure:
    n = len(residue_index)
    return Structure(
        pos=pos if pos is not None else torch.randn(n, 3, dtype=dtype),
        z=torch.full((n,), 6),
        atom_name=torch.full((n,), CA),
        residue_index=torch.tensor(residue_index),
        residue_type=torch.tensor(residue_type if residue_type is not None else [0] * n),
        chain_id=torch.tensor(chain_id if chain_id is not None else [0] * n),
    )


def _molecule(pos) -> StructureBatch:
    pos = torch.tensor(pos, dtype=torch.float32)
    return StructureBatch.from_structures([Structure(pos=pos, z=torch.full((len(pos),), 6))])


def _rotation() -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    return q * torch.sign(torch.det(q))


def test_featurizer_bases_are_abstract():
    with pytest.raises(TypeError):
        NodeFeaturizer()
    with pytest.raises(TypeError):
        EdgeFeaturizer()


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
])
def test_backbone_bond_distance_keeps_stretched_bonds_and_masks_missing_atoms(device):
    n_ca, ca_c, c_n = 1.458, 1.525, 1.329
    carbon = n_ca + ca_c
    x = torch.tensor([0, n_ca, carbon, carbon, carbon + 4 * c_n, float("nan")]) / 2
    pos = torch.stack((x, torch.zeros_like(x), torch.zeros_like(x)), dim=-1)
    bonds = torch.tensor([[0, 1, 2, 2, 4], [1, 2, 3, 4, 5]])
    structure = Structure(
        pos=pos, z=torch.tensor([7, 6, 6, 8, 7, 6]),
        atom_name=torch.tensor([ATOM_NAMES.index(name) for name in ("N", "CA", "C", "O", "N", "CA")]),
        residue_index=torch.tensor([0, 0, 0, 0, 1, 1]), residue_type=torch.zeros(6, dtype=torch.long),
        chain_id=torch.zeros(6, dtype=torch.long), node_mask=torch.tensor([True] * 5 + [False]),
        bond_index=torch.cat((bonds, bonds.flip(0)), dim=1),
    )
    batch = StructureBatch.from_structures([structure]).to(device)
    pos = batch.pos.requires_grad_()
    edges = torch.cat((bonds, torch.tensor([[0], [2]])), dim=1).to(device)
    feature = BackboneBondDistance(angstroms_per_unit=2.0).to(device)
    out = feature(batch, edges)
    expected = torch.zeros(6, 5)
    expected[:4, :4] = torch.eye(4)
    expected[2, -1] = math.log(torch.finfo(pos.dtype).eps)
    expected[3, -1] = math.log(4)
    torch.testing.assert_close(out.cpu(), expected)
    torch.testing.assert_close(feature(batch, edges.flip(0)), out)
    torch.testing.assert_close(feature(batch.with_pos(pos[:, [2, 0, 1]] + 3), edges), out)
    torch.testing.assert_close(DistanceRBF(cutoff=1.25).to(device)(batch, edges[:, 3:4]).cpu(), torch.zeros(1, 16))

    out.sum().backward()
    assert torch.isfinite(pos.grad).all()
    assert pos.grad[4].abs().sum() > 0
    assert not pos.grad[5].any()


# ----- ResidueTypeOneHot -------------------------------------------------------------


def test_residue_one_hot_marks_each_nodes_residue_type():
    types = [RESIDUE_TYPES.index("ALA"), RESIDUE_TYPES.index("TRP"), RESIDUE_TYPES.index("UNK")]
    batch = StructureBatch.from_structures([_protein([0, 1, 2], types)])
    h = ResidueTypeOneHot()(batch)
    assert h.shape == (3, len(RESIDUE_TYPES))
    assert h.dtype == torch.float32
    assert h.argmax(dim=1).tolist() == types
    assert h.sum(dim=1).tolist() == [1.0, 1.0, 1.0]


def test_residue_one_hot_width_does_not_depend_on_the_batch():
    batch = StructureBatch.from_structures([_protein([0], [0])])
    assert ResidueTypeOneHot()(batch).shape == (1, ResidueTypeOneHot().out_dim) == (1, 21)


def test_residue_one_hot_accepts_int32_codes_and_matches_pos_dtype():
    s = _protein([0, 1], dtype=torch.float64)
    s = Structure(**{**s.__dict__, "residue_type": torch.tensor([3, 4], dtype=torch.int32)})
    h = ResidueTypeOneHot()(StructureBatch.from_structures([s]))
    assert h.dtype == torch.float64
    assert h.argmax(dim=1).tolist() == [3, 4]


def test_residue_one_hot_rejects_non_protein():
    with pytest.raises(ValueError, match="protein"):
        ResidueTypeOneHot()(_molecule([[0, 0, 0]]))


# ----- SequenceSeparation ------------------------------------------------------------


def test_sequence_separation_log_scales_within_chain_and_flags_between_chains():
    batch = StructureBatch.from_structures([_protein([0, 1, 5, 0], chain_id=[0, 0, 0, 1])])
    edge_index = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 3]])
    out = SequenceSeparation()(batch, edge_index)
    assert out.shape == (4, 2)
    expected = torch.tensor([[math.log1p(1), 0], [math.log1p(1), 0], [math.log1p(5), 0], [0, 1]])
    assert torch.allclose(out, expected)


def test_sequence_separation_rows_follow_edge_order():
    batch = StructureBatch.from_structures([_protein([0, 3, 10])])
    edge_index = torch.tensor([[0, 0, 1], [2, 1, 2]])
    out = SequenceSeparation()(batch, edge_index)
    assert torch.allclose(out[:, 0], torch.log1p(torch.tensor([10.0, 3.0, 7.0])))


def test_sequence_separation_is_zero_between_chains_even_with_equal_residue_numbers():
    batch = StructureBatch.from_structures([_protein([4, 9], chain_id=[0, 1])])
    out = SequenceSeparation()(batch, torch.tensor([[0], [1]]))
    assert out.tolist() == [[0.0, 1.0]]


def test_sequence_separation_never_links_structures_in_a_batch():
    # residue_index is per structure, so a batch of two proteins still gives within-chain values.
    batch = StructureBatch.from_structures([_protein([0, 1]), _protein([0, 2])])
    out = SequenceSeparation()(batch, torch.tensor([[0, 2], [1, 3]]))
    assert torch.allclose(out[:, 0], torch.log1p(torch.tensor([1.0, 2.0])))


def test_sequence_separation_handles_no_edges():
    batch = StructureBatch.from_structures([_protein([0, 1])])
    assert SequenceSeparation()(batch, torch.zeros(2, 0, dtype=torch.long)).shape == (0, 2)


def test_sequence_separation_matches_pos_dtype():
    batch = StructureBatch.from_structures([_protein([0, 1], dtype=torch.float64)])
    assert SequenceSeparation()(batch, torch.tensor([[0], [1]])).dtype == torch.float64


def test_sequence_separation_rejects_non_protein():
    with pytest.raises(ValueError, match="protein"):
        SequenceSeparation()(_molecule([[0, 0, 0], [1, 0, 0]]), torch.tensor([[0], [1]]))


# ----- DistanceRBF -------------------------------------------------------------------


def test_distance_rbf_peaks_at_the_edge_length():
    batch = _molecule([[0, 0, 0], [3, 0, 0], [0, 7, 0]])
    rbf = DistanceRBF(num_basis=11, cutoff=10.0)  # centres at 0, 1, ..., 10 Angstrom
    out = rbf(batch, torch.tensor([[0, 0], [1, 2]]))
    assert out.shape == (2, 11)
    assert out.argmax(dim=1).tolist() == [3, 7]


def test_distance_rbf_zeroes_edges_beyond_the_cutoff():
    batch = _molecule([[0, 0, 0], [20, 0, 0]])
    out = DistanceRBF(num_basis=8, cutoff=10.0)(batch, torch.tensor([[0], [1]]))
    assert torch.equal(out, torch.zeros(1, 8))


def test_distance_rbf_out_dim_and_dtype():
    rbf = DistanceRBF(num_basis=5)
    assert rbf.out_dim == 5
    batch = StructureBatch.from_structures(
        [Structure(pos=torch.randn(2, 3, dtype=torch.float64), z=torch.ones(2, dtype=torch.long))]
    )
    assert rbf(batch, torch.tensor([[0], [1]])).dtype == torch.float64


def test_distance_rbf_works_on_molecules_and_registers_its_centres():
    rbf = DistanceRBF(num_basis=4)
    assert "rbf.centers" in dict(rbf.named_buffers())
    assert rbf(_molecule([[0, 0, 0], [1, 0, 0]]), torch.tensor([[0], [1]])).shape == (1, 4)


@pytest.mark.parametrize("num_basis, cutoff", [(0, 10.0), (4, 0.0)])
def test_distance_rbf_rejects_bad_settings(num_basis, cutoff):
    with pytest.raises(ValueError):
        DistanceRBF(num_basis=num_basis, cutoff=cutoff)


# ----- invariance --------------------------------------------------------------------


@pytest.mark.parametrize(
    "featurizer", [SequenceSeparation(), DistanceRBF(num_basis=8, cutoff=15.0)], ids=["separation", "rbf"]
)
def test_edge_features_are_invariant_to_rotation_and_translation(featurizer):
    torch.manual_seed(0)
    batch = StructureBatch.from_structures([_protein(list(range(6)), pos=3 * torch.randn(6, 3))])
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]])
    moved = batch.with_pos(batch.pos @ _rotation().T + torch.tensor([5.0, -1.0, 2.0]))
    assert torch.allclose(featurizer(batch, edge_index), featurizer(moved, edge_index), atol=1e-5)


def test_node_features_are_invariant_to_rotation_and_translation():
    batch = StructureBatch.from_structures([_protein([0, 1, 2], [1, 2, 3])])
    moved = batch.with_pos(batch.pos @ _rotation().T + 4.0)
    assert torch.equal(ResidueTypeOneHot()(batch), ResidueTypeOneHot()(moved))
