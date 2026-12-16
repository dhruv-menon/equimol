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

"""CATH backbone chains: the training corpus for backbone diffusion.

Reads the CATH 4.2 chain set released with Ingraham et al. (NeurIPS 2019) and used since by
ProteinMPNN, Chroma and AlphaFlow, so numbers stay comparable with theirs. Two files:

- ``chain_set.jsonl``: one JSON object per line, with ``name`` (e.g. "3fkf.A"), ``seq`` (one-letter,
  length R) and ``coords`` (a dict with "N", "CA", "C" and "O", each an R-long list of [x, y, z]).
  An atom the crystal structure does not resolve is [NaN, NaN, NaN].
- ``chain_set_splits.json``: ``{"train": [...], "validation": [...], "test": [...]}`` over those
  names, split by CATH topology so no fold is shared between splits. It also holds "cath_nodes",
  a chain-to-topology map that is not a split; read_splits drops it.

Neither file is vendored here; point ``root`` at a directory holding both.

Chains become atom-major Structures, four rows per residue in N, CA, C, O order, which is the
layout BackboneDiffusionTask corrupts. Unresolved atoms keep their row and are marked False in
``node_mask``, so the atom-to-residue stride stays exactly 4 and every reduction over a chain
(centre of mass, loss) can drop them.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.request import urlopen

import torch
from torch.utils.data import Dataset

from equimol.structure import ATOM_NAMES, BACKBONE_ATOMS, UNK, Structure

CHAIN_SET = "chain_set.jsonl"
CHAIN_SET_SPLITS = "chain_set_splits.json"

CHAIN_SET_URL = "https://people.csail.mit.edu/ingraham/graph-protein-design/data/cath"
"""Where the two files come from: the release accompanying Ingraham et al. (NeurIPS 2019).

chain_set.jsonl is about 490 MB, chain_set_splits.json under 1 MB. Not vendored here; the
underlying CATH data is CC-BY 4.0, so cite CATH and the paper in anything built on it.
"""

DOWNLOAD_TIMEOUT = 600.0

SPLIT = Literal["train", "validation", "test"]
"""The three splits chain_set_splits.json defines."""

RESIDUE_LETTERS = "ARNDCQEGHILKMFPSTWYV"
"""One-letter codes in RESIDUE_TYPES order, so RESIDUE_LETTERS[i] names RESIDUE_TYPES[i]."""

BACKBONE_CODES: tuple[int, ...] = tuple(ATOM_NAMES.index(name) for name in BACKBONE_ATOMS)
"""atom_name codes for N, CA, C, O: one residue's four rows, in order."""

BACKBONE_ELEMENTS: tuple[int, ...] = (7, 6, 6, 8)
"""Atomic numbers aligned with BACKBONE_ATOMS."""


def download_chain_set(root: str | Path, *, overwrite: bool = False) -> Path:
    """Download chain_set.jsonl and chain_set_splits.json into ``root`` and return it.

    Each file is written to a temporary name in the same directory and renamed only once the
    whole body has arrived, so an interrupted download never leaves a short file that later
    looks like a complete corpus. A file already present is left alone unless ``overwrite``.

    Raises:
        OSError: if a download does not match the size the server advertised.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    for name in (CHAIN_SET_SPLITS, CHAIN_SET):  # the small one first, so a typo fails fast
        destination = root / name
        if destination.exists() and not overwrite:
            continue
        handle, staging = tempfile.mkstemp(dir=root, prefix=f".{name}.")
        staging = Path(staging)
        try:
            with urlopen(f"{CHAIN_SET_URL}/{name}", timeout=DOWNLOAD_TIMEOUT) as response:  # noqa: S310
                advertised = response.headers.get("content-length")
                with open(handle, "wb") as sink:
                    shutil.copyfileobj(response, sink)
            written = staging.stat().st_size
            if advertised is not None and written != int(advertised):
                raise OSError(f"{name} is {written} bytes, server advertised {advertised}")
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)

    return root


def parse_chain(record: Mapping[str, Any]) -> Structure:
    """Turn one chain_set.jsonl record into an atom-major backbone Structure.

    Shapes (R residues, so 4R atoms):
        - pos: [4R, 3] float32; row 4r + s holds residue r's BACKBONE_ATOMS[s]
        - node_mask: [4R] bool, False where the record had NaN
        - z, atom_name, residue_index, residue_type, chain_id: [4R] long

    An unresolved atom keeps its row, zeroed, so the atom-to-residue stride stays exactly four.
    Zeroed rather than left as NaN: 0 * NaN is NaN, so a masked NaN still reaches the loss and
    takes the whole batch with it. node_mask is set even for a complete chain, because
    StructureBatch.from_structures refuses a batch where only some structures carry one.

    A letter outside RESIDUE_LETTERS becomes UNK. Backbone bonds connect present atoms.

    Raises:
        ValueError: if the record has no "seq" or "coords", "coords" is missing one of
            BACKBONE_ATOMS, the sequence is empty, or a coordinate list's length differs
            from the sequence's.
    """
    for key in ("seq", "coords"):
        if key not in record:
            raise ValueError(f"a chain record needs a {key!r} field")
    seq, coords = record["seq"], record["coords"]
    num_residues = len(seq)
    if num_residues == 0:
        raise ValueError("a chain record needs at least one residue")
    absent = [name for name in BACKBONE_ATOMS if name not in coords]
    if absent:
        raise ValueError(f"coords is missing the backbone atoms: {absent}")

    columns = []
    for name in BACKBONE_ATOMS:
        values = coords[name]
        if len(values) != num_residues:
            raise ValueError(
                f"coords[{name!r}] has {len(values)} entries but the sequence has {num_residues} residues"
            )
        columns.append(torch.tensor(values, dtype=torch.float32))  # [R, 3]

    # dim=1 interleaves the four atoms within each residue; dim=0 would put every nitrogen first.
    pos = torch.stack(columns, dim=1).reshape(num_residues * len(BACKBONE_ATOMS), 3)  # [4R, 3]
    node_mask = torch.isfinite(pos).all(dim=-1)  # [4R]
    # torch.where, not pos * mask: 0 * NaN is NaN, which would reach the loss.
    pos = torch.where(node_mask.unsqueeze(-1), pos, pos.new_zeros(()))
    slots = torch.arange(pos.shape[0]).reshape(num_residues, len(BACKBONE_ATOMS))
    src = torch.cat((slots[:, :-1].flatten(), slots[:-1, 2]))
    dst = torch.cat((slots[:, 1:].flatten(), slots[1:, 0]))
    bonds = torch.stack((src, dst))[:, node_mask[src] & node_mask[dst]]

    def per_residue(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.long).repeat_interleave(len(BACKBONE_ATOMS))

    codes = [RESIDUE_LETTERS.find(letter) for letter in seq]  # -1 for anything else
    return Structure(
        pos=pos,
        z=torch.tensor(BACKBONE_ELEMENTS, dtype=torch.long).repeat(num_residues),
        bond_index=torch.cat((bonds, bonds.flip(0)), dim=1),
        atom_name=torch.tensor(BACKBONE_CODES, dtype=torch.long).repeat(num_residues),
        residue_index=per_residue(list(range(num_residues))),
        residue_type=per_residue([UNK if code < 0 else code for code in codes]),
        chain_id=per_residue([0] * num_residues),
        node_mask=node_mask,
    )


def read_chain_set(path: str | Path, names: Collection[str] | None = None) -> Iterator[dict[str, Any]]:
    """Yield chain_set.jsonl records in file order, skipping blank lines.

    With ``names``, yields only records whose "name" is in it — still in file order, not in
    ``names`` order. Streams the file rather than reading it whole; the release is about a
    gigabyte of JSON.

    Raises:
        FileNotFoundError: if there is no file at ``path``.
        ValueError: if a non-blank line is not valid JSON.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no chain set at {path}")
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} line {number} is not valid JSON") from error
            if names is None or record.get("name") in names:
                yield record


def read_splits(path: str | Path) -> dict[str, list[str]]:
    """Read chain_set_splits.json as {split name: chain names}, each list in file order.

    Entries whose value is not a list are not splits and are left out; the release carries
    "cath_nodes" alongside the three.

    Raises:
        FileNotFoundError: if there is no file at ``path``.
        ValueError: if the file does not hold a JSON object.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no splits file at {path}")
    splits = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(splits, dict):
        raise ValueError(f"{path} must hold a JSON object, got {type(splits).__name__}")
    # The release also carries "cath_nodes", a chain-to-topology-code map rather than a split, so
    # entries that are not name lists are dropped instead of rejected.
    return {name: list(value) for name, value in splits.items() if isinstance(value, list)}


class CATHBackbones(Dataset[Structure]):
    """One split of the CATH chain set, as Structures ready for StructureBatch.from_structures.

    Parses the whole split on construction and keeps the Structures in memory (the training
    split is roughly 18k chains, a few hundred MB of coordinates), so __getitem__ is a lookup.

    Attributes:
        names: the chain names kept, in chain_set_splits.json order; aligned with the items.

    Use it with a stock DataLoader — the collate function is already written:

        loader = DataLoader(CATHBackbones(root), batch_size=8, shuffle=True,
                            collate_fn=StructureBatch.from_structures)
    """

    def __init__(
        self,
        root: str | Path,
        split: SPLIT = "train",
        *,
        min_residues: int = 1,
        max_residues: int | None = None,
    ) -> None:
        """Load ``split`` from ``root``/chain_set.jsonl, keeping chains within a length range.

        ``min_residues`` and ``max_residues`` bound R inclusively; ``max_residues=None`` sets no
        upper bound. Filtering happens after the split is read, so ``names`` reports what was
        kept, not what the split asked for.

        Raises:
            FileNotFoundError: if either file is missing from ``root``.
            ValueError: if ``split`` is not a key of the splits file, the length range is empty,
                or the split names a chain that chain_set.jsonl does not contain — a short chain
                set means a truncated download, which would otherwise train on part of the data.
        """
        if min_residues < 1:
            raise ValueError(f"min_residues must be at least 1, got {min_residues}")
        if max_residues is not None and max_residues < min_residues:
            raise ValueError(f"empty length range: {min_residues} to {max_residues} residues")
        root = Path(root)
        splits = read_splits(root / CHAIN_SET_SPLITS)
        if split not in splits:
            raise ValueError(f"{split!r} is not a split of this chain set; it has {sorted(splits)}")
        wanted = splits[split]

        records = {
            record["name"]: record for record in read_chain_set(root / CHAIN_SET, names=set(wanted))
        }
        if missing := [name for name in wanted if name not in records]:
            raise ValueError(
                f"{len(missing)} chains of the {split} split are not in {root / CHAIN_SET}, "
                f"starting with {missing[:5]}"
            )

        self.names: list[str] = []
        self._structures: list[Structure] = []
        for name in wanted:
            structure = parse_chain(records[name])
            residues = structure.num_atoms // len(BACKBONE_ATOMS)
            if residues < min_residues or (max_residues is not None and residues > max_residues):
                continue
            self.names.append(name)
            self._structures.append(structure)

    def __len__(self) -> int:
        return len(self._structures)

    def __getitem__(self, index: int) -> Structure:
        return self._structures[index]
