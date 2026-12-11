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

from dataclasses import dataclass
from typing import Any

import torch

from equimol.structure import ATOM_NAMES, Structure

# Backbone slots, in the [R, 4, 3] order used throughout this module.
BACKBONE_ATOMS: tuple[str, ...] = ("N", "CA", "C", "O")

# Atom-name code -> backbone slot (0..3), or -1 for side-chain atoms.
_BACKBONE_SLOT = torch.full((len(ATOM_NAMES),), -1, dtype=torch.long)
_BACKBONE_SLOT[[ATOM_NAMES.index(name) for name in BACKBONE_ATOMS]] = torch.arange(len(BACKBONE_ATOMS))


def structure_to_backbone(structure: Structure) -> dict[str, torch.Tensor]:
    """Gather a protein Structure's backbone atoms into residue-major tensors.

    ``structure_to_backbone(load_pdb(path))`` gives the input ProteinBackboneAdapter expects.
    A residue with no backbone atoms keeps its row: zero coordinates, an all-False mask.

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


@dataclass(frozen=True)
class ProteinBackboneTensors:
    """Tensor contract for protein backbone inputs

    Shapes:
        - coordinates: [R, 4, 3]
        - residue_types: [R] or None
        - residue_index: [R] or None
        - atom_mask: [R, 4] or None
        - batch: [R] or None

    Atom order:
        - 0: N
        - 1: CA
        - 2: C
        - 3: O
    """

    coordinates: torch.Tensor
    residue_types: torch.Tensor | None = None
    residue_index: torch.Tensor | None = None
    atom_mask: torch.Tensor | None = None
    batch: torch.Tensor | None = None


@dataclass(frozen=True)
class ProteinAtomTensors:
    """Tensor contract for atom-major protein graph inputs

    Shapes:
        - coordinates: [N, 3]
        - atom_types: [N]
        - atom_to_residue: [N]
        - residue_types: [R] or None
        - residue_index: [R] or None
        - atom_mask: [N] or None
        - batch: [N] or None
    """

    coordinates: torch.Tensor
    atom_types: torch.Tensor
    atom_to_residue: torch.Tensor
    residue_types: torch.Tensor | None = None
    residue_index: torch.Tensor | None = None
    atom_mask: torch.Tensor | None = None
    batch: torch.Tensor | None = None


class ProteinBackboneAdapter:
    """Normalize protein-like tensor data into equimol protein contracts

    Expected source fields:
        - coordinates: [R, 4, 3]
        - residue_types: [R] or None
        - residue_index: [R] or None
        - atom_mask: [R, 4] or None
        - batch: [R] or None

    Responsibilities:
        - validate residue-major backbone tensor shapes
        - normalize dtypes/devices where appropriate
        - create simple defaults where appropriate
        - wrap tensors in ProteinBackboneTensors
        - optionally convert residue-major tensors to atom-major tensors"""

    def to_backbone_tensors(self, protein: Any) -> ProteinBackboneTensors:
        """Return canonical residue-major backbone tensors.

        Shapes:
            - source coordinates: [R, 4, 3]
            - output.coordinates: [R, 4, 3]
            - output.atom_mask: [R, 4] or None
            - output.residue_types: [R] or None
            - output.residue_index: [R] or None
            - output.batch: [R] or None"""

        if not hasattr(protein, "get"):
            raise TypeError("ProteinBackboneAdapter currently expects a dict-like object.")

        coords = protein.get("coordinates")
        if coords is None:
            raise ValueError("The protein object must contain 'coordinates'.")
        if not isinstance(coords, torch.Tensor):
            coords = torch.as_tensor(coords)

        if coords.ndim != 3:
            raise ValueError(
                f"Expected protein coordinates with shape [R, 4, 3], "
                f"got {tuple(coords.shape)}."
            )
        if coords.shape[-2] != 4 or coords.shape[-1] != 3:
            raise ValueError(
                f"Expected protein coordinates with shape [R, 4, 3], "
                f"got {tuple(coords.shape)}."
            )

        coords = coords.float()
        num_residues = coords.shape[0]
        device = coords.device

        mask = protein.get("atom_mask")
        if mask is None:
            mask = torch.ones((num_residues, 4), dtype=torch.bool, device=device)
        else:
            mask = torch.as_tensor(mask, dtype=torch.bool, device=device)
            if mask.shape != (num_residues, 4):
                raise ValueError(
                    f"Expected atom_mask with shape [{num_residues}, 4], "
                    f"got {tuple(mask.shape)}."
                )

        residue_ids = protein.get("residue_types")
        if residue_ids is not None:
            residue_ids = torch.as_tensor(residue_ids, dtype=torch.long, device=device)
            if residue_ids.shape != (num_residues,):
                raise ValueError(
                    f"Expected residue_types with shape [{num_residues}], "
                    f"got {tuple(residue_ids.shape)}."
                )

        residue_idx = protein.get("residue_index")
        if residue_idx is None:
            residue_idx = torch.arange(num_residues, dtype=torch.long, device=device)
        else:
            residue_idx = torch.as_tensor(residue_idx, dtype=torch.long, device=device)
            if residue_idx.shape != (num_residues,):
                raise ValueError(
                    f"Expected residue_index with shape [{num_residues}], "
                    f"got {tuple(residue_idx.shape)}."
                )

        batch = protein.get("batch")
        if batch is None:
            batch = torch.zeros(num_residues, dtype=torch.long, device=device)
        else:
            batch = torch.as_tensor(batch, dtype=torch.long, device=device)
            if batch.shape != (num_residues,):
                raise ValueError(
                    f"Expected batch with shape [{num_residues}], "
                    f"got {tuple(batch.shape)}."
                )

        return ProteinBackboneTensors(
            coordinates=coords,
            residue_types=residue_ids,
            residue_index=residue_idx,
            atom_mask=mask,
            batch=batch,
        )

    def to_atom_tensors(self, protein: Any) -> ProteinAtomTensors:
        """Return canonical atom-major tensors derived from backbone tensors.

        Shapes:
            - source coordinates: [R, 4, 3]
            - output.coordinates: [N, 3]
            - output.atom_types: [N]
            - output.atom_to_residue: [N]

        This is a tensor view conversion step. It should not parse external
        structure files.
        """
        backbone = self.to_backbone_tensors(protein)
        coords = backbone.coordinates
        num_residues = coords.shape[0]
        device = coords.device

        coords = coords.reshape(-1, 3)

        atom_types = torch.as_tensor([0, 1, 2, 3], dtype=torch.long, device=device)
        atom_types = atom_types.repeat(num_residues)
        atom_to_residue = torch.arange(
            num_residues, dtype=torch.long, device=device
        ).repeat_interleave(4)

        return ProteinAtomTensors(
            coordinates=coords,
            atom_types=atom_types,
            atom_to_residue=atom_to_residue,
            residue_types=backbone.residue_types,
            residue_index=backbone.residue_index,
            atom_mask=backbone.atom_mask.reshape(-1),
            batch=backbone.batch.repeat_interleave(4),
        )
        
