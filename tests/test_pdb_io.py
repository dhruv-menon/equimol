import torch

from equimol.adapters import structure_to_backbone
from equimol.io import load_pdb, write_backbone_pdb
from equimol.structure import RESIDUE_TYPES

ALA, GLY = RESIDUE_TYPES.index("ALA"), RESIDUE_TYPES.index("GLY")


def test_load_pdb_backbone_parses_backbone_atoms(tmp_path):
    pdb = tmp_path / "backbone.pdb"
    pdb.write_text(
        "\n".join(
            [
                "ATOM      1  N   ALA A   7      11.000  12.000  13.000  1.00  0.00           N",
                "ATOM      2  CA  ALA A   7      14.000  15.000  16.000  1.00  0.00           C",
                "ATOM      3  C   ALA A   7      17.000  18.000  19.000  1.00  0.00           C",
                "ATOM      4  O   ALA A   7      20.000  21.000  22.000  1.00  0.00           O",
                "ATOM      5  CB  ALA A   7      99.000  99.000  99.000  1.00  0.00           C",
                "ATOM      6  N   GLY A   8       1.000   2.000   3.000  1.00  0.00           N",
                "ATOM      7  CA  GLY A   8       4.000   5.000   6.000  1.00  0.00           C",
                "ATOM      8  C   GLY A   8       7.000   8.000   9.000  1.00  0.00           C",
                "ATOM      9  OB  GLY A   8      10.000  11.000  12.000  1.00  0.00           O",
                "HETATM   10  O   HOH A   9       0.000   0.000   0.000  1.00  0.00           O",
            ]
        )
        + "\n"
    )

    out = structure_to_backbone(load_pdb(pdb))

    assert out["coordinates"].shape == torch.Size([2, 4, 3])
    assert out["atom_mask"].shape == torch.Size([2, 4])
    assert torch.equal(out["residue_types"], torch.tensor([ALA, GLY]))
    assert torch.equal(out["residue_index"], torch.tensor([0, 1]))  # contiguous, not the file's 7, 8
    assert torch.allclose(out["coordinates"][0, 1], torch.tensor([14.0, 15.0, 16.0]))
    assert torch.equal(out["atom_mask"][0], torch.tensor([True, True, True, True]))
    assert torch.equal(out["atom_mask"][1], torch.tensor([True, True, True, False]))


def test_write_backbone_pdb_roundtrips_backbone_atoms(tmp_path):
    path = tmp_path / "generated.pdb"
    coordinates = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    atom_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
    residue_types = torch.tensor([ALA, GLY])

    write_backbone_pdb(
        path,
        coordinates,
        atom_mask=atom_mask,
        residue_types=residue_types,
        residue_index=torch.tensor([10, 11]),
    )
    out = structure_to_backbone(load_pdb(path))

    assert torch.allclose(out["coordinates"], coordinates.masked_fill(~atom_mask.unsqueeze(-1), 0.0))
    assert torch.equal(out["atom_mask"], atom_mask)
    assert torch.equal(out["residue_types"], residue_types)
    assert torch.equal(out["residue_index"], torch.tensor([0, 1]))


def test_write_backbone_pdb_writes_unknown_residues_as_unk(tmp_path):
    path = tmp_path / "unk.pdb"
    write_backbone_pdb(path, torch.zeros(1, 4, 3), residue_types=torch.tensor([RESIDUE_TYPES.index("UNK")]))
    assert " UNK " in path.read_text()
