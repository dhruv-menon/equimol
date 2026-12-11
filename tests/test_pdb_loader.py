"""Tests for equimol.io.load_pdb: a PDB file in, a Structure out.

Contract these tests assume:

    from equimol.io import load_pdb
    from equimol.structure import RESIDUE_TYPES

    load_pdb(path: str | Path) -> Structure

    - Parsing is done by Biotite.
    - Keeps: the first model, the highest-occupancy alt-loc, amino-acid residues,
      heavy atoms whose names are in ATOM_NAMES. Drops hydrogens, waters, ligands.
    - bond_index comes from Biotite's residue templates, stored in both directions.
      A gap in residue numbering is a chain break: no peptide bond across it.
    - residue_index is contiguous 0..R-1 in file order; chain_id numbers chains in
      order of first appearance.
    - RESIDUE_TYPES: the 20 standard residues in alphabetical three-letter order, then
      "UNK". Any other amino acid (e.g. MSE) becomes UNK.
    - Missing file: FileNotFoundError. No protein atoms left: ValueError.
"""

from pathlib import Path

import pytest
import torch
from biotite.structure.io import pdb

from equimol.io import load_pdb, save_pdb
from equimol.structure import ATOM_NAMES, RESIDUE_TYPES, Structure

pytestmark = pytest.mark.pdb


# ----- Writing small PDB files -------------------------------------------------------


def _atom(serial, name, res, chain, seq, xyz, element, record="ATOM", altloc=" ", occupancy=1.0):
    """One PDB ATOM/HETATM line with the fixed column layout."""
    name = name if len(name) == 4 else f" {name}"
    x, y, z = xyz
    return (
        f"{record:<6}{serial:>5} {name:<4}{altloc:1}{res:>3} {chain:1}{seq:>4}    "
        f"{x:>8.3f}{y:>8.3f}{z:>8.3f}{occupancy:>6.2f}{0.0:>6.2f}          {element:>2}"
    )


ALA = [("N", (0.0, 0.0, 0.0), "N"), ("CA", (1.458, 0.0, 0.0), "C"), ("C", (2.009, 1.42, 0.0), "C"),
       ("O", (1.251, 2.39, 0.0), "O"), ("CB", (1.988, -0.773, -1.199), "C")]  # fmt: skip
GLY = [("N", (3.326, 1.555, 0.0), "N"), ("CA", (3.97, 2.85, 0.0), "C"), ("C", (5.48, 2.7, 0.0), "C"),
       ("O", (6.0, 1.6, 0.0), "O")]  # fmt: skip


def _residue(lines, res, atoms, chain, seq, shift=0.0):
    for name, xyz, element in atoms:
        lines.append(_atom(len(lines) + 1, name, res, chain, seq, tuple(v + shift for v in xyz), element))


def _write(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "test.pdb"
    path.write_text("\n".join(lines + ["END"]) + "\n")
    return path


@pytest.fixture
def dipeptide(tmp_path) -> Path:
    """ALA 10 - GLY 11 on chain A."""
    lines: list[str] = []
    _residue(lines, "ALA", ALA, "A", 10)
    _residue(lines, "GLY", GLY, "A", 11)
    return _write(tmp_path, lines)


def _pairs(structure: Structure) -> set[tuple[int, int]]:
    """Undirected bonds as sorted pairs."""
    src, dst = structure.bond_index
    return {(min(i, j), max(i, j)) for i, j in zip(src.tolist(), dst.tolist())}


# ----- Basic fields ----------------------------------------------------------------


def test_returns_a_structure_with_every_heavy_atom(dipeptide):
    s = load_pdb(dipeptide)
    assert isinstance(s, Structure)
    assert s.num_atoms == 9
    assert s.is_protein


def test_accepts_str_and_path(dipeptide):
    assert load_pdb(str(dipeptide)).num_atoms == load_pdb(dipeptide).num_atoms


def test_positions_match_the_file(dipeptide):
    s = load_pdb(dipeptide)
    expected = torch.tensor([xyz for _, xyz, _ in ALA + GLY])
    assert s.pos.is_floating_point()
    assert torch.allclose(s.pos.float(), expected, atol=1e-3)


def test_atomic_numbers_come_from_elements(dipeptide):
    s = load_pdb(dipeptide)
    assert s.z.tolist() == [7, 6, 6, 8, 6, 7, 6, 6, 8]


def test_atom_names_are_coded_against_atom_names(dipeptide):
    s = load_pdb(dipeptide)
    names = [ATOM_NAMES[i] for i in s.atom_name.tolist()]
    assert names == ["N", "CA", "C", "O", "CB", "N", "CA", "C", "O"]


def test_residue_index_is_contiguous_from_zero(dipeptide):
    # The file numbers the residues 10 and 11.
    assert load_pdb(dipeptide).residue_index.tolist() == [0] * 5 + [1] * 4


def test_residue_types_use_the_vocabulary(dipeptide):
    s = load_pdb(dipeptide)
    assert s.residue_type.tolist() == [RESIDUE_TYPES.index("ALA")] * 5 + [RESIDUE_TYPES.index("GLY")] * 4


def test_residue_vocabulary_is_alphabetical_with_unk_last():
    assert len(RESIDUE_TYPES) == 21
    assert list(RESIDUE_TYPES[:20]) == sorted(RESIDUE_TYPES[:20])
    assert RESIDUE_TYPES[-1] == "UNK"
    assert {"ALA", "GLY", "TRP", "VAL"} <= set(RESIDUE_TYPES)


# ----- Bonds -----------------------------------------------------------------------


def test_bonds_come_from_residue_templates(dipeptide):
    s = load_pdb(dipeptide)
    # ALA: N0 CA1 C2 O3 CB4; GLY: N5 CA6 C7 O8.
    expected = {(0, 1), (1, 2), (2, 3), (1, 4), (2, 5), (5, 6), (6, 7), (7, 8)}
    assert _pairs(s) == expected
    assert s.bond_index.shape == (2, 2 * len(expected))  # both directions


def test_a_numbering_gap_is_a_chain_break(tmp_path):
    lines: list[str] = []
    _residue(lines, "ALA", ALA, "A", 10)
    _residue(lines, "GLY", GLY, "A", 12)  # residue 11 is missing
    s = load_pdb(_write(tmp_path, lines))
    assert (2, 5) not in _pairs(s)
    assert s.residue_index.tolist() == [0] * 5 + [1] * 4


# ----- What gets dropped -----------------------------------------------------------


def test_hydrogens_are_dropped_and_bonds_renumbered(tmp_path):
    lines: list[str] = []
    _residue(lines, "ALA", ALA[:2], "A", 10)
    lines.append(_atom(len(lines) + 1, "H", "ALA", "A", 10, (-0.5, -0.8, 0.0), "H"))
    _residue(lines, "ALA", ALA[2:], "A", 10)
    s = load_pdb(_write(tmp_path, lines))
    assert s.num_atoms == 5
    assert 1 not in s.z.tolist()
    assert _pairs(s) == {(0, 1), (1, 2), (2, 3), (1, 4)}


def test_waters_and_ligands_are_dropped(tmp_path):
    lines: list[str] = []
    _residue(lines, "ALA", ALA, "A", 10)
    lines.append(_atom(len(lines) + 1, "O", "HOH", "A", 101, (10.0, 10.0, 10.0), "O", record="HETATM"))
    lines.append(_atom(len(lines) + 1, "C1", "GOL", "A", 102, (12.0, 10.0, 10.0), "C", record="HETATM"))
    assert load_pdb(_write(tmp_path, lines)).num_atoms == 5


def test_highest_occupancy_altloc_is_kept(tmp_path):
    lines: list[str] = []
    _residue(lines, "ALA", ALA[:4], "A", 10)
    lines.append(_atom(5, "CB", "ALA", "A", 10, (1.9, -0.7, -1.2), "C", altloc="A", occupancy=0.4))
    lines.append(_atom(6, "CB", "ALA", "A", 10, (2.1, -0.8, -1.1), "C", altloc="B", occupancy=0.6))
    s = load_pdb(_write(tmp_path, lines))
    assert s.num_atoms == 5
    cb = s.pos[s.atom_name == ATOM_NAMES.index("CB")]
    assert torch.allclose(cb.float(), torch.tensor([[2.1, -0.8, -1.1]]), atol=1e-3)


def test_only_the_first_model_is_read(tmp_path):
    lines = ["MODEL        1"]
    _residue(lines, "ALA", ALA, "A", 10)
    lines += ["ENDMDL", "MODEL        2"]
    _residue(lines, "ALA", ALA, "A", 10, shift=5.0)
    lines.append("ENDMDL")
    s = load_pdb(_write(tmp_path, lines))
    assert s.num_atoms == 5
    assert torch.allclose(s.pos[0].float(), torch.zeros(3), atol=1e-3)


def test_non_standard_residues_become_unk_and_unknown_atom_names_are_dropped(tmp_path):
    lines: list[str] = []
    _residue(lines, "ALA", ALA, "A", 10)
    for name, xyz, element in [
        ("N", (3.3, 1.6, 0.0), "N"),
        ("CA", (4.0, 2.9, 0.0), "C"),
        ("SE", (5.0, 4.0, 1.0), "SE"),
    ]:
        lines.append(_atom(len(lines) + 1, name, "MSE", "A", 11, xyz, element, record="HETATM"))
    s = load_pdb(_write(tmp_path, lines))
    assert s.num_atoms == 7  # SE is not in ATOM_NAMES
    assert s.residue_type.tolist()[5:] == [RESIDUE_TYPES.index("UNK")] * 2


# ----- Chains ----------------------------------------------------------------------


def test_chains_are_numbered_by_first_appearance(tmp_path):
    lines: list[str] = []
    _residue(lines, "GLY", GLY, "B", 1)
    _residue(lines, "ALA", ALA, "A", 1, shift=20.0)
    s = load_pdb(_write(tmp_path, lines))
    assert s.chain_id.tolist() == [0] * 4 + [1] * 5
    assert s.residue_index.tolist() == [0] * 4 + [1] * 5
    assert not any((i < 4) != (j < 4) for i, j in _pairs(s))  # no bond between chains


# ----- Errors ----------------------------------------------------------------------


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_pdb(tmp_path / "missing.pdb")


def test_a_file_without_protein_raises_value_error(tmp_path):
    lines = [_atom(1, "O", "HOH", "A", 1, (0.0, 0.0, 0.0), "O", record="HETATM")]
    with pytest.raises(ValueError, match="protein"):
        load_pdb(_write(tmp_path, lines))


# ----- save_pdb ----------------------------------------------------------------------


def _assert_same_protein(a: Structure, b: Structure) -> None:
    assert torch.allclose(a.pos, b.pos, atol=1e-3)  # PDB stores 3 decimals
    for field in ("z", "atom_name", "residue_index", "residue_type", "chain_id"):
        assert torch.equal(getattr(a, field), getattr(b, field)), field


def test_save_pdb_round_trips_through_load_pdb(dipeptide, tmp_path):
    s = load_pdb(dipeptide)
    out = tmp_path / "out.pdb"
    save_pdb(s, out)
    t = load_pdb(out)
    _assert_same_protein(s, t)
    assert _pairs(t) == _pairs(s)


def test_save_pdb_round_trips_chains_and_unknown_residues(tmp_path):
    lines: list[str] = []
    _residue(lines, "ALA", ALA, "B", 1)
    _residue(lines, "GLY", GLY, "A", 1, shift=10.0)
    lines.append(_atom(len(lines) + 1, "N", "MSE", "A", 2, (20.0, 0.0, 0.0), "N", record="HETATM"))
    lines.append(_atom(len(lines) + 1, "CA", "MSE", "A", 2, (21.5, 0.0, 0.0), "C", record="HETATM"))
    s = load_pdb(_write(tmp_path, lines))
    out = tmp_path / "out.pdb"
    save_pdb(s, out)
    _assert_same_protein(s, load_pdb(out))
    assert s.chain_id.unique().tolist() == [0, 1]
    assert s.residue_type[-1].item() == RESIDUE_TYPES.index("UNK")


def test_save_pdb_writes_ca_only_structures(dipeptide, tmp_path):
    s = load_pdb(dipeptide).ca_only()
    out = tmp_path / "ca.pdb"
    save_pdb(s, out)
    t = load_pdb(out)
    _assert_same_protein(s, t)
    assert t.num_atoms == 2


def test_save_pdb_writes_one_model_per_frame(dipeptide, tmp_path):
    s = load_pdb(dipeptide)
    frames = s.pos + torch.arange(3, dtype=torch.float32).view(3, 1, 1)  # [3, N, 3]
    out = tmp_path / "ensemble.pdb"
    save_pdb(s, out, frames=frames)

    stack = pdb.PDBFile.read(out).get_structure()
    assert stack.stack_depth() == 3
    assert torch.allclose(torch.from_numpy(stack.coord), frames, atol=1e-3)
    _assert_same_protein(load_pdb(out), s)  # load_pdb reads model 1 == frames[0] == s.pos


def test_save_pdb_single_structure_writes_one_model(dipeptide, tmp_path):
    out = tmp_path / "out.pdb"
    save_pdb(load_pdb(dipeptide), out)
    assert pdb.PDBFile.read(out).get_model_count() == 1


def test_save_pdb_accepts_frames_that_require_grad(dipeptide, tmp_path):
    s = load_pdb(dipeptide)
    save_pdb(s, tmp_path / "out.pdb", frames=s.pos.unsqueeze(0).clone().requires_grad_())


def test_save_pdb_accepts_str_and_creates_parent_dirs(dipeptide, tmp_path):
    out = tmp_path / "nested" / "dir" / "out.pdb"
    save_pdb(load_pdb(dipeptide), str(out))
    assert out.is_file()


@pytest.mark.parametrize("shape", [(9, 3), (2, 8, 3), (2, 9, 2)])
def test_save_pdb_rejects_frames_of_the_wrong_shape(dipeptide, tmp_path, shape):
    with pytest.raises(ValueError, match="frames"):
        save_pdb(load_pdb(dipeptide), tmp_path / "out.pdb", frames=torch.zeros(shape))


def test_save_pdb_rejects_non_protein(tmp_path):
    with pytest.raises(ValueError, match="protein"):
        save_pdb(Structure(pos=torch.zeros(2, 3), z=torch.tensor([6, 8])), tmp_path / "out.pdb")


def test_save_pdb_rejects_unsupported_elements(dipeptide, tmp_path):
    s = load_pdb(dipeptide)
    s = Structure(**{**s.__dict__, "z": torch.full_like(s.z, 34)})  # selenium
    with pytest.raises(ValueError, match="34"):
        save_pdb(s, tmp_path / "out.pdb")
