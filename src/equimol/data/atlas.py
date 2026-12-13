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

"""ATLAS reference ensembles: the ground truth the evaluation protocol scores against.

ATLAS (Vander Meersche et al., NAR 2024) runs 3 x 100 ns of all-atom MD per protein chain. equimol
uses it for evaluation only; nothing here is training data. See docs/evaluation-protocol.md for how
these ensembles are used.

The data is CC-BY-NC 4.0, so it is downloaded on demand and never vendored into this repository.
Cite the ATLAS paper in anything that reports numbers derived from it.
"""

from __future__ import annotations

from collections.abc import Iterator
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
from biotite.structure.io import pdb
from biotite.structure.io.xtc import XTCFile

from equimol.io import load_pdb
from equimol.structure import Structure

ATLAS_API = "https://www.dsimb.inserm.fr/ATLAS/api"
"""REST API base. Archives come from {ATLAS_API}/ATLAS/{archive}/{chain}."""

ARCHIVE = Literal["analysis", "protein", "total"]
"""Which bundle to fetch. "analysis" holds 1001 frames per replicate saved every 100 ps, plus
ATLAS's own TSV analyses (~140 MB per chain, measured on 5znj_A); "protein" holds 10001 frames at
10 ps (~0.3-1 GB); "total" adds solvent (3-17 GB). The protocol needs 1000 reference frames, so
"analysis" is the default. Its files are flat in the archive, named {chain}_R{1,2,3}.xtc alongside
{chain}.pdb."""

TEST_TARGETS = Path(__file__).parent / "atlas_test_targets.txt"
"""Resolved against this module, not the working directory, so it loads from anywhere."""

NUM_TEST_TARGETS = 82

CHAIN_PATTERN = re.compile(r"[0-9a-z]{4}_[A-Za-z0-9]+")
"""An ATLAS chain id: a lowercase PDB id, an underscore, then the chain. Guards the URL and the
directory name, both of which are built from this string."""

DOWNLOAD_TIMEOUT = 120.0

CACHE_VERSION = 1
"""Bumped whenever what the cache stores changes, so a stale cache is refused, not trusted."""

CA_SPACING = (3.0, 4.6)
"""Plausible range for consecutive Cα-Cα distances in Å. Mostly a unit check: nanometres would
land near 0.38, and a mis-selected atom set near 1.5."""

NUM_REFERENCE_FRAMES = 1000

NUM_REPLICATES = 3
EQUILIBRATION_PS = 100.0
"""ATLAS discards the first 100 ps before computing its own metrics; mirror that for comparability.
In the "analysis" bundle this drops exactly the t=0 frame, leaving 1000 frames per replicate, which
is the reference count the protocol asks for."""


def test_targets() -> list[str]:
    """Return the 82 pinned ATLAS test chain ids, e.g. ["5znj_A", "6d7y_A", ...].

    Reads atlas_test_targets.txt next to this module, skipping "#" comment lines. This list is
    frozen by the protocol: read it, never regenerate it, so numbers stay comparable.
    """
    lines = TEST_TARGETS.read_text(encoding="utf-8").splitlines()
    targets = [stripped for line in lines if (stripped := line.strip()) and not stripped.startswith("#")]
    if len(targets) != NUM_TEST_TARGETS:
        raise RuntimeError(f"Expected {NUM_TEST_TARGETS} pinned targets, found {len(targets)} in {TEST_TARGETS}")
    return targets


def download_target(
    chain: str,
    root: str | Path,
    archive: ARCHIVE = "analysis",
    overwrite: bool = False,
) -> Path:
    """Download one chain's archive into ``root`` and return the path to the extracted directory.

    Contract:
        - Skips the download when the target directory already exists, unless ``overwrite``.
        - Extracts into its own directory per chain, so one bad archive cannot touch another.
        - Raises ValueError for a chain id that is not of the form "1abc_A".

    Pitfalls:
        - ATLAS's own download script passes --no-check-certificate. Do NOT copy that: verify TLS,
          and if the certificate is genuinely broken, fail loudly rather than silently trusting it.
        - A failed download must not leave a half-extracted directory behind that the skip-check
          above would then treat as complete. Extract to a temporary path and rename on success.
        - Downloaded archives are untrusted input: refuse member paths that escape the destination
          (absolute paths or "..") instead of trusting ZipFile.extractall.
    """
    if not CHAIN_PATTERN.fullmatch(chain):
        raise ValueError(f"Expected an ATLAS chain id like '1abc_A', got {chain!r}")

    destination = Path(root) / chain
    if destination.exists():
        if not overwrite:
            return destination
        shutil.rmtree(destination)

    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"{ATLAS_API}/ATLAS/{archive}/{chain}"

    # Build in a sibling temp directory, then rename: an interrupted download leaves no directory
    # at all, rather than a partial one that the check above would treat as complete.
    staging = Path(tempfile.mkdtemp(dir=destination.parent, prefix=f".{chain}."))
    try:
        zip_path = staging / f"{chain}.zip"
        with urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response, zip_path.open("wb") as handle:  # noqa: S310
            shutil.copyfileobj(response, handle)

        extracted = staging / "extracted"
        extracted.mkdir()
        with ZipFile(zip_path) as bundle:
            _extract_safely(bundle, extracted)

        extracted.rename(destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    return destination


def _extract_safely(bundle: ZipFile, destination: Path) -> None:
    """Extract ``bundle`` into ``destination``, refusing members that would escape it.

    ZipFile.extractall trusts the names inside the archive, so a member called ``../../x`` or
    ``/etc/x`` writes outside the destination. ATLAS is a reputable source, but the archive is
    still data fetched over the network, and this is three lines.
    """
    resolved = destination.resolve()
    for member in bundle.infolist():
        target = (resolved / member.filename).resolve()
        if target != resolved and resolved not in target.parents:
            raise ValueError(f"Refusing archive member outside the destination: {member.filename!r}")
        if member.create_system == 3 and (member.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError(f"Refusing symlink in archive: {member.filename!r}")
    bundle.extractall(resolved)  # noqa: S202 - members validated above


def read_replicates(chain: str, root: str | Path) -> tuple[Structure, list[torch.Tensor]]:
    """Read one chain's trajectories from disk as Cα coordinates.

    Returns the ATLAS starting structure (Cα only) and one [frames, N, 3] float32 tensor per
    replicate, in replicate order.

    Shapes:
        - output: Structure with N atoms, and NUM_REPLICATES tensors of [frames, N, 3]

    Contract:
        - Every replicate has the same N as the starting structure, in the same residue order;
          raise ValueError if ATLAS ever disagrees rather than silently truncating.
        - Frames after the EQUILIBRATION_PS cut only.
        - Coordinates in Å.

    Pitfalls:
        - The .xtc holds every protein atom (8936 for 5znj_A), not just Cα, so select on atom name
          from the bundle's {chain}.pdb rather than assuming one atom per residue.
        - GROMACS .xtc stores nanometres, but biotite's XTCFile returns Å (verified on 5znj_A:
          median consecutive-atom distance 1.786, a bond length). Still assert Cα-Cα spacing is
          ~3.8 after selection: a silent factor of 10 would make every metric look spectacular.
        - Frames are stored unaligned; alignment belongs to the protocol step, not here.
    """
    directory = Path(root) / chain
    pdb_path = directory / f"{chain}.pdb"
    if not pdb_path.is_file():
        raise FileNotFoundError(f"No ATLAS bundle for {chain} at {directory}; download it first")

    structure = load_pdb(pdb_path).ca_only()

    # load_pdb drops hydrogens, but the trajectories keep them, so Cα positions are looked up in
    # the bundle's own PDB, whose atom order matches the .xtc exactly.
    atoms = pdb.PDBFile.read(pdb_path).get_structure(model=1)
    ca_index = np.flatnonzero(atoms.atom_name == "CA")
    if len(ca_index) != structure.num_atoms:
        raise ValueError(f"{chain}: {len(ca_index)} Cα in the PDB but {structure.num_atoms} after parsing")

    replicates = []
    for number in range(1, NUM_REPLICATES + 1):
        path = directory / f"{chain}_R{number}.xtc"
        if not path.is_file():
            raise FileNotFoundError(f"Missing replicate {number} for {chain}: {path}")

        trajectory = XTCFile.read(path)
        coord = trajectory.get_coord()
        if coord.shape[1] != atoms.array_length():
            raise ValueError(
                f"{chain} R{number}: trajectory has {coord.shape[1]} atoms, PDB has {atoms.array_length()}"
            )

        keep = trajectory.get_time() >= EQUILIBRATION_PS
        frames = torch.from_numpy(coord[keep][:, ca_index]).float()
        _check_ca_spacing(frames, f"{chain} R{number}")
        replicates.append(frames)

    return structure, replicates


def _check_ca_spacing(frames: torch.Tensor, label: str) -> None:
    """Raise ValueError unless consecutive Cα are a protein-like distance apart.

    Catches the two silent disasters at once: coordinates still in nanometres, and a selection
    that picked the wrong atoms. Uses the median over the first frame, so chain breaks (which
    are legitimately far apart) do not trip it.
    """
    spacing = (frames[0, 1:] - frames[0, :-1]).norm(dim=-1).median().item()
    low, high = CA_SPACING
    if not low <= spacing <= high:
        raise ValueError(
            f"{label}: median Cα-Cα spacing is {spacing:.3f} Å, outside {low}-{high}. "
            "Coordinates may be in nanometres, or the atom selection may be wrong."
        )


@dataclass(frozen=True)
class AtlasTarget:
    """One ATLAS chain: the structure to condition on, and the MD it is scored against."""

    chain: str
    structure: Structure
    replicates: tuple[torch.Tensor, ...]

    def __post_init__(self) -> None:
        if len(self.replicates) != NUM_REPLICATES:
            raise ValueError(f"{self.chain}: expected {NUM_REPLICATES} replicates, got {len(self.replicates)}")
        for number, frames in enumerate(self.replicates):
            if frames.ndim != 3 or frames.shape[1:] != (self.num_residues, 3):
                raise ValueError(
                    f"{self.chain} replicate {number}: expected [frames, {self.num_residues}, 3], "
                    f"got {tuple(frames.shape)}"
                )

    @property
    def num_residues(self) -> int:
        """Residue count, which is the N shared by the structure and every replicate."""
        return self.structure.num_atoms

    def reference(self, num_frames: int = 1000, replicate: int = 0) -> torch.Tensor:
        """Return [num_frames, N, 3] from one replicate, for scoring a model against.

        Frames are taken at an even stride across the whole trajectory, not the first
        ``num_frames``: the opening of a trajectory is still relaxing away from the crystal
        structure and under-represents the slow motions. The stride makes this deterministic,
        so the same call always yields the same reference.

        Raises ValueError if the replicate holds fewer than ``num_frames`` frames.
        """
        if not 0 <= replicate < NUM_REPLICATES:
            raise ValueError(f"replicate must be in [0, {NUM_REPLICATES - 1}], got {replicate}")
        return _subsample(self.replicates[replicate], num_frames, f"{self.chain} replicate {replicate}")

    def ceiling_pair(self, num_frames: int = 1000) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (replicate 0, pooled replicates 1 and 2) for the MD-vs-MD ceiling.

        Scoring one of these against the other answers "how well can anything do", since both are
        the same protein under the same force field, differing only by seed. This matches
        AlphaFlow's setup of comparing against the first replicate and pooling the other two.

        Each side holds ``num_frames`` frames, so the ceiling is not flattered by the reference
        being larger than what a model is allowed to produce.
        """
        pooled = torch.cat(self.replicates[1:])
        return (
            self.reference(num_frames, replicate=0),
            _subsample(pooled, num_frames, f"{self.chain} replicates 1+2"),
        )


def _subsample(frames: torch.Tensor, num_frames: int, label: str) -> torch.Tensor:
    """Return ``num_frames`` frames at an even stride, endpoints included."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be at least 1, got {num_frames}")
    available = len(frames)
    if available < num_frames:
        raise ValueError(f"{label}: asked for {num_frames} frames, only {available} available")
    if available == num_frames:
        return frames
    index = torch.linspace(0, available - 1, num_frames).round().long()
    return frames[index]


def load_target(chain: str, root: str | Path, cache: bool = True) -> AtlasTarget:
    """Load one target, downloading and parsing it if needed.

    With ``cache``, writes Cα coordinates to {root}/cache/{chain}.pt on first load and reads that
    afterwards, so the multi-GB archives can be deleted once every target is cached. The whole
    82-target cache is roughly 250 MB.

    The cache stores Cα coordinates only, so bump the cache's own version marker if what this
    module extracts ever changes; a stale cache that silently disagrees with the parser is worse
    than no cache.
    """
    cache_path = Path(root) / "cache" / f"{chain}.pt"
    if cache and cache_path.is_file():
        target = _read_cache(cache_path, chain)
        if target is not None:
            return target

    if not (Path(root) / chain / f"{chain}.pdb").is_file():
        download_target(chain, root)
    structure, replicates = read_replicates(chain, root)
    target = AtlasTarget(chain=chain, structure=structure, replicates=tuple(replicates))

    if cache:
        _write_cache(cache_path, target)
    return target


def _cache_fields(target: AtlasTarget) -> dict:
    """Flatten a target into plain tensors, so the cache holds no pickled equimol classes."""
    return {
        "version": CACHE_VERSION,
        "chain": target.chain,
        "structure": {name: value for name, value in asdict(target.structure).items() if value is not None},
        "replicates": list(target.replicates),
    }


def _write_cache(path: Path, target: AtlasTarget) -> None:
    """Write the cache atomically, so an interrupted write leaves no half-file to be read later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".pt.partial")
    torch.save(_cache_fields(target), staging)
    staging.replace(path)


def _read_cache(path: Path, chain: str) -> AtlasTarget | None:
    """Return the cached target, or None if the cache is stale or unreadable.

    Returning None rather than raising means a cache written by an older version is simply
    rebuilt. weights_only=True keeps this from executing arbitrary pickles.
    """
    try:
        fields = torch.load(path, weights_only=True)
    except Exception:
        return None
    if not isinstance(fields, dict) or fields.get("version") != CACHE_VERSION or fields.get("chain") != chain:
        return None
    return AtlasTarget(
        chain=chain,
        structure=Structure(**fields["structure"]),
        replicates=tuple(fields["replicates"]),
    )


def load_test_set(
    root: str | Path,
    chains: list[str] | None = None,
    cache: bool = True,
) -> Iterator[AtlasTarget]:
    """Yield targets one at a time, defaulting to the 82 from ``test_targets()``.

    An iterator because the full test set does not belong in memory at once, and because scoring
    is per target anyway. Takes an explicit ``chains`` list so the same loader can reach the 1265
    train targets later without a rewrite; note that training on those forfeits the zero-shot
    claim (see docs/evaluation-protocol.md §11).
    """
    for chain in chains if chains is not None else test_targets():
        yield load_target(chain, root, cache=cache)
