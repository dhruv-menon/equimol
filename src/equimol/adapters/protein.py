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

import torch

from equimol.structure import ATOM_NAMES, BACKBONE_ATOMS, Structure

# Atom-name code -> backbone slot (0..3), or -1 for side-chain atoms.
_BACKBONE_SLOT = torch.full((len(ATOM_NAMES),), -1, dtype=torch.long)
_BACKBONE_SLOT[[ATOM_NAMES.index(name) for name in BACKBONE_ATOMS]] = torch.arange(len(BACKBONE_ATOMS))


def structure_to_backbone(structure: Structure) -> dict[str, torch.Tensor]:
    """Gather a protein Structure's backbone atoms into residue-major tensors.

    The read-side inverse of ``write_backbone_pdb``: ``structure_to_backbone(load_pdb(path))``
    returns the [R, 4, 3] layout that writer takes. A residue with no backbone atoms keeps its
    row: zero coordinates, an all-False mask.

    Returns:
        coordinates: [R, 4, 3] float, slots in BACKBONE_ATOMS order; zeros where missing
        atom_mask: [R, 4] bool, True where the atom is present
        residue_types: [R] long, codes into RESIDUE_TYPES
        residue_index: [R] long, 0..R-1

    Raises:
        ValueError: if ``structure`` is not a protein.
    """
    if not structure.is_protein:
        raise ValueError("structure_to_backbone needs a protein Structure")

    device = structure.pos.device
    num_residues = int(structure.residue_index.max()) + 1 if structure.num_atoms else 0

    slot = _BACKBONE_SLOT.to(device)[structure.atom_name]  # [N]
    keep = slot >= 0
    residue, slot = structure.residue_index[keep], slot[keep]  # [K] each, one per backbone atom

    coordinates = structure.pos.new_zeros(num_residues, len(BACKBONE_ATOMS), 3)
    coordinates[residue, slot] = structure.pos[keep]
    atom_mask = torch.zeros(num_residues, len(BACKBONE_ATOMS), dtype=torch.bool, device=device)
    atom_mask[residue, slot] = True

    # Scatter over all atoms, so a residue with no backbone atoms still gets its type.
    residue_types = structure.residue_type.new_zeros(num_residues)
    residue_types[structure.residue_index] = structure.residue_type

    return {
        "coordinates": coordinates,
        "atom_mask": atom_mask,
        "residue_types": residue_types,
        "residue_index": torch.arange(num_residues, device=device),
    }
