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

"""One frame of a molecule or protein: the object every loader produces.

Loaders build a Structure; graph builders turn it into model inputs. Only facts
read from the input live here. Derived quantities (angles, torsions, distances,
edge features) are computed elsewhere, on demand.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, fields, replace

import torch

# AlphaFold's 37 heavy-atom names; protein `atom_name` codes index into this tuple.
ATOM_NAMES: tuple[str, ...] = (
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1",
    "SG", "CD", "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD", "CE",
    "CE1", "CE2", "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1",
    "NH2", "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT",
)  # fmt: skip
CA = ATOM_NAMES.index("CA")

# The four backbone slots, in the atom-major order used for every protein in this package:
# a chain of R residues is [4R, 3], with row 4r + s holding residue r's BACKBONE_ATOMS[s].
BACKBONE_ATOMS: tuple[str, ...] = ("N", "CA", "C", "O")

# The 20 standard residues in alphabetical order (AlphaFold's order), then UNK for any
# other residue; protein `residue_type` codes index into this tuple.
RESIDUE_TYPES: tuple[str, ...] = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "UNK",
)  # fmt: skip
UNK = RESIDUE_TYPES.index("UNK")

PROTEIN_FIELDS = ("atom_name", "residue_index", "residue_type", "chain_id")
# Per-atom Structure fields, concatenated along the atom axis when batching.
ATOM_FIELDS = ("pos", "z", *PROTEIN_FIELDS, "node_mask")

_INT_DTYPES = frozenset({torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64})


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Structure:
    """One frame of a molecule or protein.

    Fields:
        pos: [N, 3] float32 or float64, Angstrom.
        z: [N] integer, atomic numbers.
        bond_index: [2, E] integer, each bond stored in both directions.
            None = bonds unknown; empty [2, 0] = known to have no bonds.
        bond_order: [E], aligned with bond_index, equal in both directions.
        atom_name: [N] integer, index into ATOM_NAMES.
        residue_index: [N] integer.
        residue_type: [N] integer.
        chain_id: [N] integer.
        node_mask: [N] bool, True for real atoms. None = every atom is real.

    The four protein fields are all given or all None. Invalid input raises
    ValueError on construction.

    node_mask marks atoms that hold a row without being part of the structure: a backbone
    oxygen missing from a residue keeps its slot so the atom-to-residue layout stays regular.
    Such an atom must be left out of any reduction over the structure — a centre of mass, a
    mean, a loss — or its placeholder coordinate moves a quantity it never belonged to. It is
    independent of the protein fields: a structure may have either, both or neither.
    """

    pos: torch.Tensor
    z: torch.Tensor
    bond_index: torch.Tensor | None = None
    bond_order: torch.Tensor | None = None
    atom_name: torch.Tensor | None = None
    residue_index: torch.Tensor | None = None
    residue_type: torch.Tensor | None = None
    chain_id: torch.Tensor | None = None
    node_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        _check(
            self.pos.ndim == 2 and self.pos.shape[1] == 3,
            f"pos must have shape [N, 3], got {tuple(self.pos.shape)}",
        )
        _check(self.pos.is_floating_point(), f"pos must be floating point, got {self.pos.dtype}")
        n = self.num_atoms
        self._check_int("z", self.z, (n,))
        if self.bond_index is not None:
            self._check_bonds(n)
        if self.bond_order is not None:
            self._check_bond_order()
        self._check_protein_fields(n)
        if self.node_mask is not None:
            _check(
                self.node_mask.shape == (n,),
                f"node_mask must have shape [{n}], got {tuple(self.node_mask.shape)}",
            )
            _check(
                self.node_mask.dtype == torch.bool,
                f"node_mask must be a boolean tensor, got {self.node_mask.dtype}",
            )

    @property
    def num_atoms(self) -> int:
        return self.pos.shape[0]

    @property
    def is_protein(self) -> bool:
        return self.atom_name is not None

    def ca_only(self) -> Structure:
        """Return a new Structure holding only the CA atoms.

        Bonds between two kept atoms are kept and renumbered; all others are dropped.
        Unknown bonds (None) stay unknown.
        """
        _check(self.is_protein, "ca_only() needs the protein fields; this Structure has none")
        keep = self.atom_name == CA

        bond_index, bond_order = None, None
        if self.bond_index is not None:
            keep_bond = keep[self.bond_index[0]] & keep[self.bond_index[1]]
            new_index = torch.full_like(self.atom_name, -1)
            new_index[keep] = torch.arange(int(keep.sum()), dtype=new_index.dtype, device=new_index.device)
            bond_index = new_index[self.bond_index[:, keep_bond]]
            if self.bond_order is not None:
                bond_order = self.bond_order[keep_bond]

        return replace(
            self,
            bond_index=bond_index,
            bond_order=bond_order,
            **{name: getattr(self, name)[keep] for name in ATOM_FIELDS
               if getattr(self, name) is not None},  # fmt: skip
        )

    # ----- Validation helpers ---------------------------------------------------------

    @staticmethod
    def _check_int(name: str, tensor: torch.Tensor, shape: tuple[int, ...]) -> None:
        _check(tensor.shape == shape, f"{name} must have shape {list(shape)}, got {tuple(tensor.shape)}")
        _check(tensor.dtype in _INT_DTYPES, f"{name} must be an integer tensor, got {tensor.dtype}")

    def _check_bonds(self, n: int) -> None:
        bonds = self.bond_index
        _check(
            bonds.ndim == 2 and bonds.shape[0] == 2,
            f"bond_index must have shape [2, E], got {tuple(bonds.shape)}",
        )
        _check(bonds.dtype in _INT_DTYPES, f"bond_index must be an integer tensor, got {bonds.dtype}")
        _check(bool(((bonds >= 0) & (bonds < n)).all()), f"bond_index has an atom index outside [0, {n})")
        _check(not bool((bonds[0] == bonds[1]).any()), "bond_index has a self-loop")
        num_bonds = bonds.shape[1]
        _check(torch.unique(bonds, dim=1).shape[1] == num_bonds, "bond_index has a duplicate bond")
        # Symmetric iff adding every reversed bond creates no new column.
        both = torch.cat([bonds, bonds.flip(0)], dim=1)
        _check(torch.unique(both, dim=1).shape[1] == num_bonds, "bond_index is missing a reverse bond")

    def _check_bond_order(self) -> None:
        _check(self.bond_index is not None, "bond_order needs bond_index")
        num_bonds = self.bond_index.shape[1]
        _check(
            self.bond_order.shape == (num_bonds,),
            f"bond_order must have shape [{num_bonds}], got {tuple(self.bond_order.shape)}",
        )
        # Find each bond's reverse by encoding (i, j) as i * N + j.
        src, dst = self.bond_index
        n = self.num_atoms
        keys = src * n + dst
        sorted_keys, order = torch.sort(keys)
        reverse = order[torch.searchsorted(sorted_keys, dst * n + src)]
        _check(
            bool(torch.equal(self.bond_order, self.bond_order[reverse])),
            "bond_order differs between the two directions of a bond",
        )

    def _check_protein_fields(self, n: int) -> None:
        given = [getattr(self, name) is not None for name in PROTEIN_FIELDS]
        if not any(given):
            return
        _check(all(given), f"protein fields {PROTEIN_FIELDS} must be all given or all None")
        for name in PROTEIN_FIELDS:
            self._check_int(name, getattr(self, name), (n,))
        _check(
            bool(((self.atom_name >= 0) & (self.atom_name < len(ATOM_NAMES))).all()),
            "atom_name has a code outside ATOM_NAMES",
        )


@dataclass(frozen=True)
class StructureBatch:
    """Several Structures joined into one, the input every graph builder and model takes.

    Holds the same fields as Structure, concatenated along the atom axis, plus:
        batch: [N_total] integer, which structure each atom belongs to. Non-decreasing, so each
            structure's atoms are contiguous: [0, 0, 0, 1, 1, 2, ...].
        num_structures: number of structures, including any with no atoms.
        node_mask: [N_total] bool, True for real atoms. None = every atom is real.

    bond_index is offset into the concatenated atoms and never links two structures;
    residue_index and chain_id stay numbered within each structure. Build one with
    from_structures(); get the pieces back with to_structures().
    """

    pos: torch.Tensor
    z: torch.Tensor
    batch: torch.Tensor
    num_structures: int
    bond_index: torch.Tensor | None = None
    bond_order: torch.Tensor | None = None
    atom_name: torch.Tensor | None = None
    residue_index: torch.Tensor | None = None
    residue_type: torch.Tensor | None = None
    chain_id: torch.Tensor | None = None
    node_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        # The concatenation is itself a valid (disconnected) Structure, so reuse its checks.
        joined = self._joined()
        n = joined.num_atoms
        Structure._check_int("batch", self.batch, (n,))
        _check(self.num_structures >= 0, f"num_structures must be >= 0, got {self.num_structures}")
        if n:
            _check(
                bool((self.batch >= 0).all()) and int(self.batch.max()) < self.num_structures,
                f"batch has a structure index outside [0, {self.num_structures})",
            )
            _check(bool((self.batch[1:] >= self.batch[:-1]).all()), "batch must be non-decreasing")
        if self.bond_index is not None:
            src, dst = self.bond_index
            _check(bool((self.batch[src] == self.batch[dst]).all()), "bond_index links two structures")

    @classmethod
    def from_structures(cls, structures: list[Structure]) -> StructureBatch:
        """Concatenate structures, offsetting bond indices by each structure's first atom.

        All structures must agree on which optional fields they have (protein fields,
        bond_index, bond_order), so the batch never has fields known for only some atoms.
        """
        _check(len(structures) > 0, "from_structures needs at least one Structure")
        for name in ("bond_index", "bond_order", "atom_name", "node_mask"):
            given = {getattr(s, name) is not None for s in structures}
            _check(len(given) == 1, f"{name} must be given for all structures or none")

        first = structures[0]
        counts = torch.tensor([s.num_atoms for s in structures], device=first.pos.device)
        joined = {name: torch.cat([getattr(s, name) for s in structures]) for name in ATOM_FIELDS
                  if getattr(first, name) is not None}  # fmt: skip
        if first.bond_index is not None:
            offsets = torch.cumsum(counts, 0) - counts
            joined["bond_index"] = torch.cat([s.bond_index + offset for s, offset in zip(structures, offsets)], dim=1)
        if first.bond_order is not None:
            joined["bond_order"] = torch.cat([s.bond_order for s in structures])
        batch = torch.repeat_interleave(torch.arange(len(structures), device=counts.device), counts)
        return cls(batch=batch, num_structures=len(structures), **joined)

    def to_structures(self) -> list[Structure]:
        """Split back into one Structure per batch entry; the inverse of from_structures."""
        counts = torch.bincount(self.batch, minlength=self.num_structures).tolist()
        starts = [sum(counts[:i]) for i in range(len(counts))]
        per_atom = {name: getattr(self, name).split(counts) for name in ATOM_FIELDS
                    if getattr(self, name) is not None}  # fmt: skip
        structures = []
        for i, start in enumerate(starts):
            fields_i = {name: parts[i] for name, parts in per_atom.items()}
            if self.bond_index is not None:
                mine = self.batch[self.bond_index[0]] == i
                fields_i["bond_index"] = self.bond_index[:, mine] - start
                if self.bond_order is not None:
                    fields_i["bond_order"] = self.bond_order[mine]
            structures.append(Structure(**fields_i))
        return structures

    @property
    def num_atoms(self) -> int:
        return self.pos.shape[0]

    @property
    def is_protein(self) -> bool:
        return self.atom_name is not None

    def ca_only(self) -> StructureBatch:
        """Return a new batch holding only the CA atoms of every structure."""
        _check(self.is_protein, "ca_only() needs the protein fields; this batch has none")
        ca = self._joined().ca_only()
        keep = self.atom_name == CA
        return replace(self, batch=self.batch[keep], **{f.name: getattr(ca, f.name) for f in fields(ca)})

    def to(self, device: torch.device | str) -> StructureBatch:
        """Return a copy with every tensor on ``device``."""
        moved = {f.name: getattr(self, f.name) for f in fields(self)}
        return replace(self, **{k: v.to(device) for k, v in moved.items() if isinstance(v, torch.Tensor)})

    def with_pos(self, pos: torch.Tensor) -> StructureBatch:
        """Return a copy with new positions and the same topology, e.g. at each sampling step.

        Only ``pos`` is checked: everything else is unchanged and was validated when this batch
        was built, so the full validation is skipped. ``pos`` is stored as given, keeping its
        autograd graph.
        """
        _check(
            pos.shape == self.pos.shape,
            f"pos must have shape {list(self.pos.shape)}, got {tuple(pos.shape)}",
        )
        _check(pos.is_floating_point(), f"pos must be floating point, got {pos.dtype}")
        _check(pos.device == self.pos.device, f"pos must be on {self.pos.device}, got {pos.device}")
        moved = copy.copy(self)
        object.__setattr__(moved, "pos", pos)  # frozen dataclass: bypasses __post_init__ on purpose
        return moved

    def _joined(self) -> Structure:
        """The concatenated fields as one Structure (validates them on construction)."""
        return Structure(**{f.name: getattr(self, f.name) for f in fields(Structure)})
