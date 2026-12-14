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
from concurrent.futures import ThreadPoolExecutor
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen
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
"""Which bundle to fetch, with the per-chain size:

- "analysis": 1001 frames per replicate at 100 ps, plus ATLAS's TSV analyses (~140 MB)
- "protein": 10001 frames at 10 ps (0.3-1 GB)
- "total": as "protein", with solvent (3-17 GB)

Archive members are flat: {chain}.pdb and {chain}_R{1,2,3}.xtc."""

TEST_TARGETS = Path(__file__).parent / "atlas_test_targets.txt"

NUM_TEST_TARGETS = 82

CHAIN_PATTERN = re.compile(r"[0-9a-z]{4}_[A-Za-z0-9]+")
"""An ATLAS chain id: a lowercase PDB id, an underscore, then the chain."""

DOWNLOAD_TIMEOUT = 600.0

DOWNLOAD_SEGMENTS = 4
"""Concurrent byte ranges per archive. The server throttles one connection to ~0.3 MB/s but
accepts range requests, so four roughly doubles throughput; 8 and 12 measured no better once
server variance is allowed for. Four is also what ATLAS's own aria2c script uses."""

CACHE_VERSION = 1
"""Bump when the cached fields change; caches written by another version are rebuilt."""

CA_SPACING = (3.0, 4.6)
"""Plausible range for consecutive Cα-Cα distances in Å."""

NUM_REFERENCE_FRAMES = 1000

NUM_REPLICATES = 3
EQUILIBRATION_PS = 100.0
"""Discarded before use, as ATLAS does for its own metrics. In the "analysis" bundle this drops the
t=0 frame, leaving 1000 frames per replicate."""


def test_targets() -> list[str]:
    """Return the 82 ATLAS test chain ids, e.g. ["5znj_A", "6d7y_A", ...].

    The list is frozen by docs/evaluation-protocol.md; regenerating it breaks comparability with
    published numbers.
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
    segments: int = DOWNLOAD_SEGMENTS,
) -> Path:
    """Download one chain's archive into ``root``/{chain} and return that directory.

    Fetches ``segments`` byte ranges concurrently, falling back to one request if the server does
    not report a size. Returns an existing directory untouched unless ``overwrite``. Raises
    ValueError for a chain id that is not of the form "1abc_A", and OSError if the assembled
    archive does not match the advertised size. An interrupted download leaves no directory
    behind, so a partial fetch is never mistaken for a complete one.
    """
    if not CHAIN_PATTERN.fullmatch(chain):
        raise ValueError(f"Expected an ATLAS chain id like '1abc_A', got {chain!r}")
    if segments < 1:
        raise ValueError(f"segments must be at least 1, got {segments}")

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
        _fetch(url, zip_path, segments)

        extracted = staging / "extracted"
        extracted.mkdir()
        with ZipFile(zip_path) as bundle:
            _extract_safely(bundle, extracted)

        extracted.rename(destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    return destination


def _archive_size(url: str) -> int | None:
    """Total bytes of the archive, or None if the server will not serve ranges."""
    request = Request(url, headers={"Range": "bytes=0-0"})
    try:
        with urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:  # noqa: S310
            content_range = response.headers.get("content-range")
    except HTTPError:
        return None
    if not content_range or "/" not in content_range:
        return None
    total = content_range.rsplit("/", 1)[1]
    return int(total) if total.isdigit() else None


def _fetch(url: str, destination: Path, segments: int) -> None:
    """Download ``url`` to ``destination``, in ``segments`` concurrent byte ranges where possible."""
    size = _archive_size(url) if segments > 1 else None
    if size is None:
        with urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response, destination.open("wb") as handle:  # noqa: S310
            shutil.copyfileobj(response, handle)
        return

    step = size // segments
    spans = [(i * step, (i + 1) * step - 1 if i < segments - 1 else size - 1) for i in range(segments)]
    parts = [destination.with_suffix(f".part{i}") for i in range(segments)]

    def fetch_span(span_and_part: tuple[tuple[int, int], Path]) -> None:
        (start, end), part = span_and_part
        request = Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response, part.open("wb") as handle:  # noqa: S310
            shutil.copyfileobj(response, handle)

    with ThreadPoolExecutor(max_workers=segments) as pool:
        list(pool.map(fetch_span, zip(spans, parts, strict=True)))

    with destination.open("wb") as combined:
        for part in parts:
            with part.open("rb") as piece:
                shutil.copyfileobj(piece, combined)
            part.unlink()

    if destination.stat().st_size != size:
        raise OSError(f"{url}: expected {size} bytes, assembled {destination.stat().st_size}")


def _extract_safely(bundle: ZipFile, destination: Path) -> None:
    """Extract ``bundle`` into ``destination``, rejecting members that escape it or are symlinks.

    ``ZipFile.extractall`` trusts the names in the archive, so a member named ``../../x`` writes
    outside the destination.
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
    """Read one chain's trajectories as Cα coordinates in Å.

    Returns the ATLAS starting structure, Cα only, and one [frames, N, 3] float32 tensor per
    replicate, covering the frames after the EQUILIBRATION_PS cut. Raises ValueError if a
    replicate disagrees with the structure on atom count.

    Frames are returned unaligned; superposition belongs to docs/evaluation-protocol.md §5.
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

    Catches both coordinates left in nanometres and a wrong atom selection. Takes the median over
    the first frame, so legitimate chain breaks do not trip it.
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

        Frames are taken deterministically at an even stride over the whole trajectory, rather
        than from the start, which is still relaxing away from the experimental structure.

        Raises ValueError if the replicate holds fewer than ``num_frames`` frames.
        """
        if not 0 <= replicate < NUM_REPLICATES:
            raise ValueError(f"replicate must be in [0, {NUM_REPLICATES - 1}], got {replicate}")
        return _subsample(self.replicates[replicate], num_frames, f"{self.chain} replicate {replicate}")

    def ceiling_pair(self, num_frames: int = 1000) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (replicate 0, pooled replicates 1 and 2) for the MD-vs-MD ceiling.

        Both sides are the same protein under the same force field, differing only by seed, so
        scoring one against the other bounds what any model can achieve. Each side holds
        ``num_frames`` frames.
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

    With ``cache``, Cα coordinates are written to {root}/cache/{chain}.pt on first load and read
    from there afterwards, so the archives can be deleted once every target is cached; all 82
    come to roughly 250 MB. See CACHE_VERSION.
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
    """Flatten a target into plain tensors; the cache holds no pickled equimol classes."""
    return {
        "version": CACHE_VERSION,
        "chain": target.chain,
        "structure": {name: value for name, value in asdict(target.structure).items() if value is not None},
        "replicates": list(target.replicates),
    }


def _write_cache(path: Path, target: AtlasTarget) -> None:
    """Write the cache atomically; an interrupted write leaves no file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".pt.partial")
    torch.save(_cache_fields(target), staging)
    staging.replace(path)


def _read_cache(path: Path, chain: str) -> AtlasTarget | None:
    """Return the cached target, or None if the cache is stale or unreadable, so it is rebuilt."""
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

    An iterator because the full test set does not fit in memory at once. ``chains`` accepts any
    chain list, including the ATLAS train split.
    """
    for chain in chains if chains is not None else test_targets():
        yield load_target(chain, root, cache=cache)
