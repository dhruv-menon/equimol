"""One frame of a molecule or protein: the object every loader produces.

Loaders build a Structure; graph builders turn it into model inputs. Only facts
read from the input live here. Derived quantities (angles, torsions, distances,
edge features) are computed elsewhere, on demand.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

# AlphaFold's 37 heavy-atom names; protein `atom_name` codes index into this tuple.
ATOM_NAMES: tuple[str, ...] = (
    "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1",
    "SG", "CD", "CD1", "CD2", "ND1", "ND2", "OD1", "OD2", "SD", "CE",
    "CE1", "CE2", "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1",
    "NH2", "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT",
)  # fmt: skip
CA = ATOM_NAMES.index("CA")

# The 20 standard residues in alphabetical order (AlphaFold's order), then UNK for any
# other residue; protein `residue_type` codes index into this tuple.
RESIDUE_TYPES: tuple[str, ...] = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "UNK",
)  # fmt: skip
UNK = RESIDUE_TYPES.index("UNK")

PROTEIN_FIELDS = ("atom_name", "residue_index", "residue_type", "chain_id")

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

    The four protein fields are all given or all None. Invalid input raises
    ValueError on construction.
    """

    pos: torch.Tensor
    z: torch.Tensor
    bond_index: torch.Tensor | None = None
    bond_order: torch.Tensor | None = None
    atom_name: torch.Tensor | None = None
    residue_index: torch.Tensor | None = None
    residue_type: torch.Tensor | None = None
    chain_id: torch.Tensor | None = None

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
            **{name: getattr(self, name)[keep] for name in ("pos", "z", *PROTEIN_FIELDS)},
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
