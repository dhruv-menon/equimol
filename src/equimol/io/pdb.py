# --------------------------------------------------------
#  █▀▀▀▀ ▄▀▀▀▄ █   █ ▀█▀ █▄ ▄█ ▄▀▀▀▄ █
#  █▀▀▀  █ ▀▄▀ █   █  █  █ ▀ █ █   █ █
#  ▀▀▀▀▀  ▀▀ ▀  ▀▀▀  ▀▀▀ ▀   ▀  ▀▀▀  ▀▀▀▀▀
#
# equimol: equivariant graph neural networks for molecules and proteins
# Author: Dhruv Menon
#
# Apache License 2.0. See LICENSE in the repo root.
# Copyright (c) 2026 Dhruv Menon
# --------------------------------------------------------

from __future__ import annotations

from pathlib import Path

import biotite.structure as struc
import numpy as np
import torch
from biotite.structure.io import pdb

from equimol.adapters.protein import BACKBONE_ATOMS
from equimol.structure import ATOM_NAMES, RESIDUE_TYPES, UNK, Structure

_ATOM_CODE = {name: i for i, name in enumerate(ATOM_NAMES)}
_RESIDUE_CODE = {name: i for i, name in enumerate(RESIDUE_TYPES)}
# Every name in ATOM_NAMES is a C, N, O or S atom. (biotite.structure.info.atomic_number
# needs Biotite >= 2, which drops Python 3.10.)
_ATOMIC_NUMBER = {"C": 6, "N": 7, "O": 8, "S": 16}


def load_pdb(path: str | Path) -> Structure:
    """Read the first model of a PDB file as an all-heavy-atom protein Structure.

    Keeps amino-acid atoms whose names are in ATOM_NAMES (used AF37, so hydrogens, waters and
    ligands are dropped) and the highest-occupancy alt-loc. Bonds come from Biotite's
    residue templates and are stored in both directions. Residues outside the 20
    standard ones (e.g. MSE) become UNK.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"no PDB file at {path}")
    atoms = pdb.PDBFile.read(path).get_structure(model=1, altloc="occupancy", include_bonds=True)
    atoms = atoms[struc.filter_amino_acids(atoms) & np.isin(atoms.atom_name, ATOM_NAMES)]
    if atoms.array_length() == 0:
        raise ValueError(f"no protein atoms found in {path}")

    atom_ids = np.arange(atoms.array_length())
    ij = torch.from_numpy(atoms.bonds.as_array()[:, :2].T.astype(np.int64))  # [2, B]

    def long(values) -> torch.Tensor:
        return torch.as_tensor(np.asarray(values), dtype=torch.long)

    return Structure(
        pos=torch.from_numpy(atoms.coord).float(),
        z=long([_ATOMIC_NUMBER[element] for element in atoms.element]),
        bond_index=torch.cat([ij, ij.flip(0)], dim=1),  # [2, 2B]
        atom_name=long([_ATOM_CODE[name] for name in atoms.atom_name]),
        residue_index=long(struc.get_residue_positions(atoms, atom_ids)),
        residue_type=long([_RESIDUE_CODE.get(name, UNK) for name in atoms.res_name]),
        chain_id=long(struc.get_chain_positions(atoms, atom_ids)),
    )


# PDB chain IDs are one character; chain_id codes map onto these in order.
_CHAIN_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_ELEMENT = {z: element for element, z in _ATOMIC_NUMBER.items()}


def save_pdb(structure: Structure, path: str | Path, frames: torch.Tensor | None = None) -> None:
    """Write a protein Structure to a PDB file; the inverse of load_pdb.

    With ``frames`` ([M, N, 3]), writes M models that share ``structure``'s topology, e.g. an
    ensemble of sampled conformations; ``structure.pos`` is then ignored. Without it, writes
    ``structure.pos`` as a single model.

    Residues are numbered ``residue_index + 1`` and chains lettered A, B, ... from ``chain_id``,
    so a round trip keeps atoms, residues and chain grouping but not the original file's labels.
    Bonds are not written: readers rebuild them from residue templates, as load_pdb does.

    Raises:
        ValueError: if ``structure`` is not a protein, ``frames`` has the wrong shape, an atom's
            element is not C, N, O or S, or there are more chains than PDB chain IDs.
    """
    if not structure.is_protein:
        raise ValueError("save_pdb needs a protein Structure")
    n = structure.num_atoms
    coords = structure.pos.unsqueeze(0) if frames is None else frames
    if coords.ndim != 3 or coords.shape[1:] != (n, 3):
        raise ValueError(f"frames must have shape [M, {n}, 3], got {tuple(coords.shape)}")
    if n and int(structure.chain_id.max()) >= len(_CHAIN_LETTERS):
        raise ValueError(f"PDB supports at most {len(_CHAIN_LETTERS)} chains")
    unknown = set(structure.z.tolist()) - _ELEMENT.keys()
    if unknown:
        raise ValueError(f"save_pdb writes C, N, O and S atoms only, got atomic numbers {sorted(unknown)}")

    atoms = struc.AtomArrayStack(coords.shape[0], n)
    atoms.coord = coords.detach().cpu().numpy().astype(np.float32)
    atoms.atom_name = np.array(ATOM_NAMES)[structure.atom_name.cpu().numpy()]
    atoms.res_name = np.array(RESIDUE_TYPES)[structure.residue_type.cpu().numpy()]
    atoms.res_id = structure.residue_index.cpu().numpy() + 1
    atoms.chain_id = np.array(list(_CHAIN_LETTERS))[structure.chain_id.cpu().numpy()]
    atoms.element = np.array([_ELEMENT[z] for z in structure.z.tolist()], dtype="U2")
    atoms.hetero = np.zeros(n, dtype=bool)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    file = pdb.PDBFile()
    file.set_structure(atoms if frames is not None else atoms[0])
    file.write(path)


def write_backbone_pdb(
    path: str | Path,
    coordinates: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
    residue_types: torch.Tensor | None = None,
    residue_index: torch.Tensor | None = None,
    chain_id: str = "A",
) -> None:
    """Write [R, 4, 3] backbone coordinates (N, CA, C, O) to a PDB file.

    ``residue_types`` are codes into RESIDUE_TYPES (default GLY); masked-out atoms are skipped.
    """
    path = Path(path)

    if coordinates.ndim != 3 or coordinates.shape[1:] != (4, 3):
        raise ValueError(f"coordinates must have shape [R, 4, 3], got {tuple(coordinates.shape)}")
    if not torch.is_floating_point(coordinates):
        coordinates = coordinates.float()

    num_residues = coordinates.shape[0]
    device = coordinates.device

    if atom_mask is None:
        atom_mask = torch.ones((num_residues, 4), dtype=torch.bool, device=device)
    else:
        atom_mask = torch.as_tensor(atom_mask, dtype=torch.bool, device=device)
        if atom_mask.shape != (num_residues, 4):
            raise ValueError(f"atom_mask must have shape [{num_residues}, 4]")

    if residue_types is None:
        residue_types = torch.full((num_residues,), RESIDUE_TYPES.index("GLY"), dtype=torch.long)
    else:
        residue_types = torch.as_tensor(residue_types, dtype=torch.long)
        if residue_types.shape != (num_residues,):
            raise ValueError(f"residue_types must have shape [{num_residues}]")

    if residue_index is None:
        residue_index = torch.arange(1, num_residues + 1, dtype=torch.long)
    else:
        residue_index = torch.as_tensor(residue_index, dtype=torch.long)
        if residue_index.shape != (num_residues,):
            raise ValueError(f"residue_index must have shape [{num_residues}]")

    if len(chain_id) != 1:
        raise ValueError("chain_id must be a single character")

    path.parent.mkdir(parents=True, exist_ok=True)
    serial = 1
    lines = []
    coords_cpu = coordinates.detach().cpu()

    for residue_i in range(num_residues):
        res_id = int(residue_types[residue_i].item())
        resname = RESIDUE_TYPES[res_id] if 0 <= res_id < len(RESIDUE_TYPES) else "UNK"
        resid = int(residue_index[residue_i].item())

        for atom_i, atom_name in enumerate(BACKBONE_ATOMS):
            if not bool(atom_mask[residue_i, atom_i].item()):
                continue
            x, y, z = coords_cpu[residue_i, atom_i].tolist()
            element = atom_name[0]
            lines.append(
                f"ATOM  {serial:5d} {atom_name:^4s} {resname:>3s} {chain_id:1s}"
                f"{resid:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
                f"  1.00  0.00          {element:>2s}\n"
            )
            serial += 1

    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")
