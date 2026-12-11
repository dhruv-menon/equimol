"""Tests for equimol.structure.Structure, the single geometric object every loader produces.

Contract these tests assume (from the agreed field list):

    from equimol.structure import ATOM_NAMES, Structure

    Structure(
        pos,                  # [N, 3] float32 or float64, Angstrom. Required.
        z,                    # [N] long, atomic numbers. Required.
        bond_index=None,      # [2, E] long, every bond stored in BOTH directions.
                              #   None = bonds unknown; empty [2, 0] = known to have no bonds.
        bond_order=None,      # [E] aligned with bond_index; needs bond_index.
        atom_name=None,       # [N] long, index into ATOM_NAMES (e.g. "N", "CA", "C", "O").
        residue_index=None,   # [N] long, residue each atom belongs to.
        residue_type=None,    # [N] long, per atom.
        chain_id=None,        # [N] long, per atom.
    )

    - One Structure is one frame.
    - The four protein fields are all given or all None.
    - Invalid input raises ValueError when the Structure is built.
    - structure.ca_only() returns a NEW Structure with only the CA atoms.
"""

import pytest
import torch

from equimol.structure import ATOM_NAMES, Structure, StructureBatch

pytestmark = pytest.mark.structure


def _code(name: str) -> int:
    return ATOM_NAMES.index(name)


def _both_directions(pairs: list[tuple[int, int]]) -> torch.Tensor:
    src = [i for i, j in pairs] + [j for i, j in pairs]
    dst = [j for i, j in pairs] + [i for i, j in pairs]
    return torch.tensor([src, dst], dtype=torch.long)


def water(**overrides) -> Structure:
    fields = dict(
        pos=torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
        z=torch.tensor([8, 1, 1]),
        bond_index=_both_directions([(0, 1), (0, 2)]),
    )
    fields.update(overrides)
    return Structure(**fields)


def dipeptide_fields() -> dict:
    """Two residues, backbone atoms only: N CA C O | N CA C O, one chain."""
    names = ["N", "CA", "C", "O"] * 2
    return dict(
        pos=torch.arange(24, dtype=torch.float32).reshape(8, 3),
        z=torch.tensor([7, 6, 6, 8] * 2),
        bond_index=_both_directions([(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (5, 6), (6, 7)]),
        atom_name=torch.tensor([_code(n) for n in names]),
        residue_index=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
        residue_type=torch.tensor([3, 3, 3, 3, 7, 7, 7, 7]),
        chain_id=torch.zeros(8, dtype=torch.long),
    )


PROTEIN_FIELDS = ["atom_name", "residue_index", "residue_type", "chain_id"]


# ----- Required fields -------------------------------------------------------------


def test_minimal_structure_needs_only_pos_and_z():
    s = Structure(pos=torch.zeros(2, 3), z=torch.tensor([1, 1]))
    assert s.pos.shape == (2, 3)
    assert s.bond_index is None
    assert all(getattr(s, name) is None for name in PROTEIN_FIELDS)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pos_accepts_float32_and_float64(dtype):
    s = Structure(pos=torch.zeros(2, 3, dtype=dtype), z=torch.tensor([1, 1]))
    assert s.pos.dtype == dtype


@pytest.mark.parametrize(
    "pos",
    [
        torch.zeros(2, 2),  # not 3D
        torch.zeros(2, 3, 1),  # wrong rank
        torch.zeros(2, 3, dtype=torch.long),  # not floating point
    ],
)
def test_bad_pos_raises(pos):
    with pytest.raises(ValueError):
        Structure(pos=pos, z=torch.tensor([1, 1]))


@pytest.mark.parametrize(
    "z",
    [
        torch.tensor([1.0, 1.0]),  # not integer
        torch.tensor([1, 1, 1]),  # length != N
        torch.tensor([[1], [1]]),  # wrong rank
    ],
)
def test_bad_z_raises(z):
    with pytest.raises(ValueError):
        Structure(pos=torch.zeros(2, 3), z=z)


# ----- Bonds -----------------------------------------------------------------------


def test_bonds_none_means_unknown_and_empty_means_none_present():
    unknown = Structure(pos=torch.zeros(1, 3), z=torch.tensor([18]))
    assert unknown.bond_index is None

    known_empty = Structure(pos=torch.zeros(1, 3), z=torch.tensor([18]), bond_index=torch.zeros(2, 0, dtype=torch.long))
    assert known_empty.bond_index is not None
    assert known_empty.bond_index.shape == (2, 0)


def test_valid_bonds_are_kept():
    s = water()
    assert s.bond_index.shape == (2, 4)


@pytest.mark.parametrize(
    "bond_index",
    [
        torch.tensor([[0, 1], [1, 0]], dtype=torch.float32),  # not integer
        torch.tensor([0, 1, 1, 0]),  # not [2, E]
        _both_directions([(0, 3)]),  # index out of range (N = 3)
        _both_directions([(0, -1)]),  # negative index
        torch.tensor([[1], [1]]),  # self-loop
        torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]]),  # duplicate bond
        torch.tensor([[0], [1]]),  # one direction only
    ],
)
def test_bad_bond_index_raises(bond_index):
    with pytest.raises(ValueError):
        water(bond_index=bond_index)


def test_bond_order_aligned_with_bonds_is_accepted():
    s = water(bond_order=torch.ones(4, dtype=torch.long))
    assert s.bond_order.shape == (4,)


def test_bond_order_without_bonds_raises():
    with pytest.raises(ValueError):
        water(bond_index=None, bond_order=torch.ones(4, dtype=torch.long))


def test_bond_order_with_wrong_length_raises():
    with pytest.raises(ValueError):
        water(bond_order=torch.ones(3, dtype=torch.long))


def test_bond_order_must_match_in_both_directions():
    # bond_index columns: 0->1, 0->2, 1->0, 2->0. Give 0->1 order 2 but 1->0 order 1.
    with pytest.raises(ValueError):
        water(bond_order=torch.tensor([2, 1, 1, 1]))


# ----- Protein fields ----------------------------------------------------------------


def test_atom_names_include_the_backbone():
    for name in ["N", "CA", "C", "O"]:
        assert name in ATOM_NAMES


def test_protein_fields_are_stored_per_atom():
    s = Structure(**dipeptide_fields())
    for name in PROTEIN_FIELDS:
        assert getattr(s, name).shape == (8,)


@pytest.mark.parametrize("missing", PROTEIN_FIELDS)
def test_protein_fields_are_all_or_none(missing):
    fields = dipeptide_fields()
    fields[missing] = None
    with pytest.raises(ValueError):
        Structure(**fields)


@pytest.mark.parametrize("name", PROTEIN_FIELDS)
def test_protein_field_with_wrong_length_raises(name):
    fields = dipeptide_fields()
    fields[name] = fields[name][:-1]
    with pytest.raises(ValueError):
        Structure(**fields)


@pytest.mark.parametrize("name", PROTEIN_FIELDS)
def test_protein_field_must_be_integer(name):
    fields = dipeptide_fields()
    fields[name] = fields[name].float()
    with pytest.raises(ValueError):
        Structure(**fields)


def test_atom_name_outside_the_vocabulary_raises():
    fields = dipeptide_fields()
    fields["atom_name"] = fields["atom_name"].clone()
    fields["atom_name"][0] = len(ATOM_NAMES)
    with pytest.raises(ValueError):
        Structure(**fields)


# ----- ca_only -----------------------------------------------------------------------


def test_ca_only_keeps_one_atom_per_residue_with_every_field_sliced():
    fields = dipeptide_fields()
    ca = Structure(**fields).ca_only()

    keep = torch.tensor([1, 5])  # the two CA atoms
    assert torch.equal(ca.pos, fields["pos"][keep])
    assert torch.equal(ca.z, torch.tensor([6, 6]))
    assert torch.equal(ca.atom_name, torch.tensor([_code("CA")] * 2))
    assert torch.equal(ca.residue_index, torch.tensor([0, 1]))
    assert torch.equal(ca.residue_type, torch.tensor([3, 7]))
    assert torch.equal(ca.chain_id, torch.tensor([0, 0]))


def test_ca_only_returns_a_new_structure_and_leaves_the_original_alone():
    s = Structure(**dipeptide_fields())
    ca = s.ca_only()
    assert isinstance(ca, Structure)
    assert ca is not s
    assert s.pos.shape == (8, 3)
    assert s.bond_index.shape == (2, 14)


def test_ca_only_drops_bonds_to_removed_atoms():
    # No two CA atoms are bonded, so the bonds become known-empty, not unknown.
    ca = Structure(**dipeptide_fields()).ca_only()
    assert ca.bond_index is not None
    assert ca.bond_index.shape == (2, 0)


def test_ca_only_keeps_and_renumbers_bonds_between_kept_atoms():
    fields = dipeptide_fields()
    # Add an artificial CA1-CA2 bond (atoms 1 and 5) with order 2; the backbone bonds get order 1.
    fields["bond_index"] = torch.cat([fields["bond_index"], _both_directions([(1, 5)])], dim=1)
    fields["bond_order"] = torch.tensor([1] * 14 + [2, 2])

    ca = Structure(**fields).ca_only()
    pairs = set(zip(ca.bond_index[0].tolist(), ca.bond_index[1].tolist()))
    assert pairs == {(0, 1), (1, 0)}
    assert torch.equal(ca.bond_order, torch.tensor([2, 2]))


def test_ca_only_keeps_unknown_bonds_unknown():
    fields = dipeptide_fields()
    fields["bond_index"] = None
    assert Structure(**fields).ca_only().bond_index is None


def test_ca_only_keeps_the_pos_dtype():
    fields = dipeptide_fields()
    fields["pos"] = fields["pos"].double()
    assert Structure(**fields).ca_only().pos.dtype == torch.float64


def test_ca_only_needs_protein_fields():
    with pytest.raises(ValueError):
        water().ca_only()


# ----- StructureBatch ----------------------------------------------------------------


def _mol(n: int, bonds: list[tuple[int, int]] | None = None, order: list[int] | None = None) -> Structure:
    """A molecule with n atoms and optional undirected bonds (stored both ways)."""
    bond_index = bond_order = None
    if bonds is not None:
        pairs = bonds + [(j, i) for i, j in bonds]
        bond_index = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T
        if order is not None:
            bond_order = torch.tensor(order + order, dtype=torch.long)
    return Structure(pos=torch.randn(n, 3), z=torch.arange(1, n + 1), bond_index=bond_index, bond_order=bond_order)


def _prot(names: list[str], residues: list[int], chains: list[int] | None = None) -> Structure:
    n = len(names)
    return Structure(
        pos=torch.randn(n, 3),
        z=torch.full((n,), 6),
        atom_name=torch.tensor([ATOM_NAMES.index(name) for name in names], dtype=torch.long),
        residue_index=torch.tensor(residues, dtype=torch.long),
        residue_type=torch.zeros(n, dtype=torch.long),
        chain_id=torch.tensor(chains if chains is not None else [0] * n, dtype=torch.long),
    )


def _assert_same(a: Structure, b: Structure) -> None:
    for name in ("pos", "z", "bond_index", "bond_order", "atom_name", "residue_index", "residue_type", "chain_id"):
        x, y = getattr(a, name), getattr(b, name)
        assert (x is None) == (y is None), name
        if x is not None:
            assert torch.equal(x, y), name


def test_batch_concatenates_atoms_and_numbers_structures():
    a, b = _mol(2), _mol(3)
    batch = StructureBatch.from_structures([a, b])
    assert batch.num_atoms == 5
    assert batch.num_structures == 2
    assert batch.batch.tolist() == [0, 0, 1, 1, 1]
    assert batch.batch.dtype == torch.long
    assert torch.equal(batch.pos, torch.cat([a.pos, b.pos]))
    assert torch.equal(batch.z, torch.cat([a.z, b.z]))


def test_batch_offsets_bonds_by_each_structures_first_atom():
    batch = StructureBatch.from_structures([_mol(2, [(0, 1)]), _mol(3, [(0, 2)])])
    pairs = set(zip(batch.bond_index[0].tolist(), batch.bond_index[1].tolist()))
    assert pairs == {(0, 1), (1, 0), (2, 4), (4, 2)}


def test_batch_keeps_bond_order_aligned():
    batch = StructureBatch.from_structures([_mol(2, [(0, 1)], [2]), _mol(3, [(0, 2), (1, 2)], [1, 3])])
    order = dict(zip(zip(batch.bond_index[0].tolist(), batch.bond_index[1].tolist()), batch.bond_order.tolist()))
    assert order[(0, 1)] == order[(1, 0)] == 2
    assert order[(2, 4)] == 1
    assert order[(3, 4)] == order[(4, 3)] == 3


def test_batch_keeps_protein_numbering_per_structure():
    a = _prot(["N", "CA", "C"], [0, 0, 0])
    b = _prot(["N", "CA", "N", "CA"], [0, 0, 1, 1], chains=[0, 0, 1, 1])
    batch = StructureBatch.from_structures([a, b])
    assert batch.residue_index.tolist() == [0, 0, 0, 0, 0, 1, 1]
    assert batch.chain_id.tolist() == [0, 0, 0, 0, 0, 1, 1]
    assert batch.is_protein


def test_batch_round_trips_through_to_structures():
    structures = [_mol(2, [(0, 1)], [1]), _mol(1, [], []), _mol(3, [(0, 1), (1, 2)], [2, 1])]
    back = StructureBatch.from_structures(structures).to_structures()
    assert len(back) == 3
    for original, restored in zip(structures, back):
        _assert_same(original, restored)


def test_batch_round_trips_proteins_and_unknown_bonds():
    structures = [_prot(["N", "CA"], [0, 0]), _prot(["CA", "CA", "CA"], [0, 1, 2])]
    batch = StructureBatch.from_structures(structures)
    assert batch.bond_index is None
    for original, restored in zip(structures, batch.to_structures()):
        _assert_same(original, restored)


def test_batch_handles_empty_structures():
    empty = Structure(pos=torch.zeros(0, 3), z=torch.zeros(0, dtype=torch.long))
    batch = StructureBatch.from_structures([_mol(2), empty, _mol(1)])
    assert batch.num_structures == 3
    assert batch.batch.tolist() == [0, 0, 2]
    assert [s.num_atoms for s in batch.to_structures()] == [2, 0, 1]


def test_batch_keeps_trailing_empty_structures():
    empty = Structure(pos=torch.zeros(0, 3), z=torch.zeros(0, dtype=torch.long))
    batch = StructureBatch.from_structures([_mol(2), empty, empty])
    assert batch.num_structures == 3
    assert [s.num_atoms for s in batch.to_structures()] == [2, 0, 0]


def test_batch_ca_only_keeps_ca_atoms_of_every_structure():
    a = _prot(["N", "CA", "C"], [0, 0, 0])
    b = _prot(["N", "CA", "N", "CA"], [0, 0, 1, 1])
    batch = StructureBatch.from_structures([a, b]).ca_only()
    assert isinstance(batch, StructureBatch)
    assert batch.batch.tolist() == [0, 1, 1]
    assert batch.num_structures == 2
    assert torch.equal(batch.pos, torch.stack([a.pos[1], b.pos[1], b.pos[3]]))
    assert batch.residue_index.tolist() == [0, 0, 1]


def test_batch_ca_only_renumbers_bonds_within_structures():
    ca = ATOM_NAMES.index("CA")
    s = Structure(
        pos=torch.randn(3, 3),
        z=torch.full((3,), 6),
        bond_index=torch.tensor([[0, 2], [2, 0]]),  # CA - CA across the N in between
        atom_name=torch.tensor([ca, ATOM_NAMES.index("N"), ca]),
        residue_index=torch.tensor([0, 1, 1]),
        residue_type=torch.zeros(3, dtype=torch.long),
        chain_id=torch.zeros(3, dtype=torch.long),
    )
    batch = StructureBatch.from_structures([s, s]).ca_only()
    pairs = set(zip(batch.bond_index[0].tolist(), batch.bond_index[1].tolist()))
    assert pairs == {(0, 1), (1, 0), (2, 3), (3, 2)}


def test_batch_ca_only_rejects_non_protein():
    with pytest.raises(ValueError, match="protein"):
        StructureBatch.from_structures([_mol(2)]).ca_only()


def test_batch_to_moves_every_tensor_and_returns_a_new_batch():
    batch = StructureBatch.from_structures([_mol(2, [(0, 1)])])
    moved = batch.to("cpu")
    assert moved is not batch
    assert moved.num_structures == 1
    assert torch.equal(moved.bond_index, batch.bond_index)


_ACCELERATOR = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None


@pytest.mark.skipif(_ACCELERATOR is None, reason="needs a CUDA or MPS device")
def test_batch_to_moves_tensors_to_an_accelerator():
    batch = StructureBatch.from_structures([_prot(["N", "CA"], [0, 0]), _prot(["CA"], [0])])
    moved = batch.to(_ACCELERATOR)
    for name in ("pos", "z", "batch", "atom_name", "residue_index", "residue_type", "chain_id"):
        assert getattr(moved, name).device.type == _ACCELERATOR, name


def test_with_pos_replaces_positions_and_keeps_topology():
    batch = StructureBatch.from_structures([_mol(2, [(0, 1)], [1]), _mol(3, [(1, 2)], [2])])
    original = batch.pos.clone()
    new = torch.randn(5, 3)
    moved = batch.with_pos(new)
    assert moved is not batch
    assert moved.pos is new
    assert torch.equal(batch.pos, original)  # the original batch is untouched
    for name in ("z", "batch", "bond_index", "bond_order"):
        assert getattr(moved, name) is getattr(batch, name), name
    assert moved.num_structures == batch.num_structures


def test_with_pos_keeps_the_autograd_graph():
    batch = StructureBatch.from_structures([_mol(3)])
    x = torch.randn(3, 3, requires_grad=True)
    batch.with_pos(x * 2).pos.sum().backward()
    assert torch.equal(x.grad, torch.full((3, 3), 2.0))


def test_with_pos_skips_full_validation(monkeypatch):
    batch = StructureBatch.from_structures([_mol(2, [(0, 1)])])

    def fail(*args, **kwargs):
        raise AssertionError("full validation ran")

    monkeypatch.setattr(StructureBatch, "__post_init__", fail)
    batch.with_pos(torch.randn(2, 3))


@pytest.mark.parametrize(
    "pos, message",
    [
        (torch.randn(4, 3), "shape"),
        (torch.randn(5, 2), "shape"),
        (torch.ones(5, 3, dtype=torch.long), "floating"),
        (torch.randn(5, 3, device="meta"), "on"),
    ],
)
def test_with_pos_rejects_bad_positions(pos, message):
    batch = StructureBatch.from_structures([_mol(2), _mol(3)])
    with pytest.raises(ValueError, match=message):
        batch.with_pos(pos)


def test_batch_is_frozen():
    batch = StructureBatch.from_structures([_mol(2)])
    with pytest.raises(AttributeError):
        batch.pos = torch.zeros(2, 3)


def test_from_structures_rejects_an_empty_list():
    with pytest.raises(ValueError):
        StructureBatch.from_structures([])


@pytest.mark.parametrize(
    "structures",
    [
        [_mol(2, [(0, 1)]), _mol(2)],  # bonds known for one, unknown for the other
        [_mol(2, [(0, 1)], [1]), _mol(2, [(0, 1)])],  # bond_order for one only
        [_prot(["CA"], [0]), _mol(1)],  # protein and molecule
    ],
)
def test_from_structures_rejects_mixed_optional_fields(structures):
    with pytest.raises(ValueError, match="all structures or none"):
        StructureBatch.from_structures(structures)


def _fields(**overrides):
    base = dict(
        pos=torch.zeros(3, 3), z=torch.ones(3, dtype=torch.long), batch=torch.tensor([0, 0, 1]), num_structures=2
    )
    return {**base, **overrides}


def test_batch_reuses_structure_validation():
    with pytest.raises(ValueError, match="pos"):
        StructureBatch(**_fields(pos=torch.zeros(3, 2)))


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(batch=torch.tensor([0, 0])), "batch"),  # wrong length
        (dict(batch=torch.tensor([0.0, 0.0, 1.0])), "batch"),  # not integer
        (dict(batch=torch.tensor([0, 0, 2])), "outside"),  # index >= num_structures
        (dict(batch=torch.tensor([0, -1, 0])), "outside"),  # negative
        (dict(batch=torch.tensor([1, 0, 1])), "non-decreasing"),  # not contiguous
        (dict(num_structures=-1, batch=torch.zeros(0, dtype=torch.long), pos=torch.zeros(0, 3),
              z=torch.zeros(0, dtype=torch.long)), "num_structures"),
        (dict(bond_index=torch.tensor([[1, 2], [2, 1]])), "links two structures"),
    ],
)  # fmt: skip
def test_batch_rejects_invalid_fields(overrides, message):
    with pytest.raises(ValueError, match=message):
        StructureBatch(**_fields(**overrides))
