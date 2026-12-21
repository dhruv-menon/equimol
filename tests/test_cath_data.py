"""Tests for equimol.data.cath, the CATH 4.2 chain set as atom-major backbone Structures.

Contract these tests assume:

    from equimol.data.cath import CATHBackbones, parse_chain, read_chain_set, read_splits

    parse_chain(record) -> Structure
        One chain_set.jsonl record (name / seq / coords with N, CA, C, O) becomes 4R atoms,
        four rows per residue in BACKBONE_ATOMS order. Unresolved atoms ([NaN, NaN, NaN] in
        the record) keep their row, are zeroed in pos, and are False in node_mask. node_mask
        is always a tensor, never None.

    read_chain_set(path, names=None) -> Iterator[dict]
        Records in file order, blank lines skipped, optionally filtered to `names`.

    read_splits(path) -> dict[str, list[str]]
        chain_set_splits.json as {split: [chain names]}.

    CATHBackbones(root, split="train", *, min_residues=1, max_residues=None)
        A torch Dataset of Structures for one split, ordered by the splits file, length-filtered,
        and collated by StructureBatch.from_structures.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from equimol.data import cath
from equimol.data.cath import (
    BACKBONE_CODES,
    BACKBONE_ELEMENTS,
    CHAIN_SET,
    CHAIN_SET_SPLITS,
    RESIDUE_LETTERS,
    CATHBackbones,
    download_chain_set,
    parse_chain,
    read_chain_set,
    read_splits,
)
from equimol.structure import BACKBONE_ATOMS
from equimol.structure import ATOM_NAMES, RESIDUE_TYPES, UNK, Structure, StructureBatch

pytestmark = pytest.mark.data

NAN = float("nan")


def _coordinate(residue: int, slot: int) -> list[float]:
    """A value unique to one (residue, slot), so a misplaced row is visible."""
    return [float(4 * residue + slot), float(residue), float(slot)]


def _record(
    name: str = "1a0aA",
    seq: str = "AGW",
    missing: set[tuple[int, int]] = frozenset(),
) -> dict:
    """A chain_set.jsonl record for len(seq) residues, with `missing` (residue, slot) unresolved."""
    coords = {
        atom: [
            [NAN, NAN, NAN] if (residue, slot) in missing else _coordinate(residue, slot)
            for residue in range(len(seq))
        ]
        for slot, atom in enumerate(BACKBONE_ATOMS)
    }
    return {"name": name, "seq": seq, "coords": coords, "num_chains": 1}


def _write_chain_set(root: Path, records: list[dict]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / CHAIN_SET
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def _write_splits(root: Path, splits: dict[str, list[str]]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / CHAIN_SET_SPLITS
    path.write_text(json.dumps(splits), encoding="utf-8")
    return path


def _corpus(root: Path, names: list[str], residues: int = 3) -> None:
    """A chain set plus a splits file that puts every name in train."""
    _write_chain_set(root, [_record(name=name, seq="A" * residues) for name in names])
    _write_splits(root, {"train": list(names), "validation": [], "test": []})


# ----- the one-letter table -------------------------------------------------------------


def test_residue_letters_line_up_with_residue_types():
    """RESIDUE_LETTERS[i] must name RESIDUE_TYPES[i], or every sequence decodes to the wrong residue."""
    assert len(RESIDUE_LETTERS) == len(RESIDUE_TYPES) - 1  # every type but UNK
    assert RESIDUE_LETTERS[0] == "A" and RESIDUE_TYPES[0] == "ALA"
    assert RESIDUE_LETTERS[RESIDUE_TYPES.index("TRP")] == "W"
    assert RESIDUE_LETTERS[RESIDUE_TYPES.index("GLY")] == "G"
    assert len(set(RESIDUE_LETTERS)) == len(RESIDUE_LETTERS)


def test_backbone_codes_are_the_four_backbone_atoms_in_order():
    assert BACKBONE_CODES == tuple(ATOM_NAMES.index(name) for name in ("N", "CA", "C", "O"))
    assert BACKBONE_ELEMENTS == (7, 6, 6, 8)


# ----- parse_chain ----------------------------------------------------------------------


def test_parse_chain_lays_atoms_out_four_to_a_residue():
    structure = parse_chain(_record(seq="AGW"))

    assert isinstance(structure, Structure)
    assert structure.pos.shape == (12, 3)
    assert structure.pos.dtype == torch.float32
    for residue in range(3):
        for slot in range(4):
            assert structure.pos[4 * residue + slot].tolist() == _coordinate(residue, slot)


def test_parse_chain_tags_each_row_with_its_backbone_atom():
    structure = parse_chain(_record(seq="AGW"))

    assert structure.atom_name.tolist() == list(BACKBONE_CODES) * 3
    assert structure.z.tolist() == list(BACKBONE_ELEMENTS) * 3


def test_parse_chain_numbers_residues_and_puts_the_chain_in_one_piece():
    structure = parse_chain(_record(seq="AGW"))

    assert structure.residue_index.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
    assert structure.chain_id.tolist() == [0] * 12


def test_parse_chain_decodes_the_sequence_to_residue_types():
    structure = parse_chain(_record(seq="AGW"))

    expected = [RESIDUE_TYPES.index(name) for name in ("ALA", "GLY", "TRP")]
    assert structure.residue_type.tolist() == [code for code in expected for _ in range(4)]


def test_parse_chain_reads_an_unknown_letter_as_unk():
    structure = parse_chain(_record(seq="AXG"))

    assert structure.residue_type[4:8].tolist() == [UNK] * 4


def test_parse_chain_marks_unresolved_atoms_in_the_node_mask():
    structure = parse_chain(_record(seq="AGW", missing={(1, 3), (2, 0)}))

    expected = [True] * 12
    expected[4 * 1 + 3] = False
    expected[4 * 2 + 0] = False
    assert structure.node_mask.dtype == torch.bool
    assert structure.node_mask.tolist() == expected


def test_parse_chain_never_leaves_a_nan_in_pos():
    """0 * NaN is NaN, so a masked NaN would still reach the loss."""
    structure = parse_chain(_record(seq="AGW", missing={(1, 3), (2, 0)}))

    assert bool(torch.isfinite(structure.pos).all())
    assert structure.pos[4 * 1 + 3].tolist() == [0.0, 0.0, 0.0]
    assert structure.pos[4 * 2 + 0].tolist() == [0.0, 0.0, 0.0]


def test_parse_chain_keeps_the_rows_of_a_wholly_unresolved_residue():
    """The stride must stay four, or residue r stops living at rows 4r..4r+3."""
    structure = parse_chain(_record(seq="AGW", missing={(1, slot) for slot in range(4)}))

    assert structure.pos.shape == (12, 3)
    assert structure.node_mask[4:8].tolist() == [False] * 4
    assert structure.node_mask[:4].tolist() == [True] * 4
    assert structure.node_mask[8:].tolist() == [True] * 4
    assert structure.residue_index.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]


def test_parse_chain_always_sets_a_node_mask():
    """from_structures refuses a batch where only some structures carry a mask."""
    complete = parse_chain(_record(seq="AGW"))

    assert complete.node_mask is not None
    assert complete.node_mask.tolist() == [True] * 12


def test_parse_chain_adds_backbone_bonds_between_present_atoms():
    structure = parse_chain(_record(seq="AGW", missing={(1, 3), (2, 0)}))

    forward = {(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (5, 6), (9, 10), (10, 11)}
    assert set(map(tuple, structure.bond_index.T.tolist())) == forward | {
        (dst, src) for src, dst in forward
    }
    assert structure.bond_order is None
    assert structure.is_protein


def test_parse_chain_omits_peptide_bonds_across_chain_breaks():
    record = _record()
    record["coords"]["N"][1] = [12.0, 0.0, 0.0]
    record["coords"]["N"][2] = [10.0, 1.0, 2.0]  # Exactly 4 Å from the preceding C.

    structure = parse_chain(record)

    forward = {(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7), (6, 8), (8, 9), (9, 10), (10, 11)}
    assert set(map(tuple, structure.bond_index.T.tolist())) == forward | {
        (dst, src) for src, dst in forward
    }
    assert structure.pos.shape == (12, 3)


def test_parse_chain_rejects_a_coordinate_list_of_the_wrong_length():
    record = _record(seq="AGW")
    record["coords"]["O"] = record["coords"]["O"][:2]

    with pytest.raises(ValueError):
        parse_chain(record)


def test_parse_chain_rejects_a_record_missing_a_backbone_atom():
    record = _record(seq="AGW")
    del record["coords"]["CA"]

    with pytest.raises(ValueError):
        parse_chain(record)


@pytest.mark.parametrize("key", ["seq", "coords"])
def test_parse_chain_rejects_a_record_missing_a_required_key(key):
    record = _record(seq="AGW")
    del record[key]

    with pytest.raises(ValueError):
        parse_chain(record)


def test_parse_chain_rejects_an_empty_chain():
    with pytest.raises(ValueError):
        parse_chain(_record(seq=""))


# ----- read_chain_set and read_splits ----------------------------------------------------


def test_read_chain_set_yields_every_record_in_file_order(tmp_path):
    path = _write_chain_set(tmp_path, [_record(name="aaa"), _record(name="bbb"), _record(name="ccc")])

    assert [record["name"] for record in read_chain_set(path)] == ["aaa", "bbb", "ccc"]


def test_read_chain_set_filters_to_the_names_asked_for(tmp_path):
    path = _write_chain_set(tmp_path, [_record(name="aaa"), _record(name="bbb"), _record(name="ccc")])

    kept = [record["name"] for record in read_chain_set(path, names={"ccc", "aaa"})]

    assert kept == ["aaa", "ccc"]  # file order, not the order of `names`


def test_read_chain_set_skips_blank_lines(tmp_path):
    path = tmp_path / CHAIN_SET
    path.write_text(f"\n{json.dumps(_record(name='aaa'))}\n\n{json.dumps(_record(name='bbb'))}\n\n", encoding="utf-8")

    assert [record["name"] for record in read_chain_set(path)] == ["aaa", "bbb"]


def test_read_chain_set_streams_rather_than_materialising(tmp_path):
    """A gigabyte of JSON must not be read into a list before the first record comes back.

    A line the reader would choke on, placed second: a reader that parses the file up front
    raises before yielding anything, a streaming one hands back the first record first.
    """
    path = tmp_path / CHAIN_SET
    path.write_text(json.dumps(_record(name="aaa")) + "\n{not json}\n", encoding="utf-8")

    records = read_chain_set(path)

    assert next(records)["name"] == "aaa"
    with pytest.raises(ValueError):
        next(records)


def test_read_chain_set_complains_about_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(read_chain_set(tmp_path / "absent.jsonl"))


def test_read_chain_set_complains_about_a_broken_line(tmp_path):
    path = tmp_path / CHAIN_SET
    path.write_text(json.dumps(_record()) + "\n{not json}\n", encoding="utf-8")

    with pytest.raises(ValueError):
        list(read_chain_set(path))


def test_read_splits_returns_each_split_in_file_order(tmp_path):
    path = _write_splits(tmp_path, {"train": ["bbb", "aaa"], "validation": ["ccc"], "test": []})

    splits = read_splits(path)

    assert splits == {"train": ["bbb", "aaa"], "validation": ["ccc"], "test": []}


def test_read_splits_complains_about_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_splits(tmp_path / "absent.json")


# ----- CATHBackbones ---------------------------------------------------------------------


def test_dataset_holds_one_item_per_chain_in_the_split(tmp_path):
    _corpus(tmp_path, ["aaa", "bbb", "ccc"])

    dataset = CATHBackbones(tmp_path)

    assert len(dataset) == 3
    assert dataset.names == ["aaa", "bbb", "ccc"]
    assert all(isinstance(dataset[i], Structure) for i in range(3))


def test_dataset_follows_the_splits_file_order_not_the_chain_set_order(tmp_path):
    _write_chain_set(tmp_path, [_record(name="aaa"), _record(name="bbb"), _record(name="ccc")])
    _write_splits(tmp_path, {"train": ["ccc", "aaa"], "validation": ["bbb"], "test": []})

    assert CATHBackbones(tmp_path).names == ["ccc", "aaa"]


def test_dataset_reads_the_split_it_is_asked_for(tmp_path):
    _write_chain_set(tmp_path, [_record(name="aaa"), _record(name="bbb")])
    _write_splits(tmp_path, {"train": ["aaa"], "validation": ["bbb"], "test": []})

    assert CATHBackbones(tmp_path, "validation").names == ["bbb"]
    assert len(CATHBackbones(tmp_path, "test")) == 0


def test_dataset_items_carry_the_parsed_coordinates(tmp_path):
    _write_chain_set(tmp_path, [_record(name="aaa", seq="AGW", missing={(0, 2)})])
    _write_splits(tmp_path, {"train": ["aaa"], "validation": [], "test": []})

    structure = CATHBackbones(tmp_path)[0]

    assert structure.pos.shape == (12, 3)
    assert structure.node_mask[2].item() is False
    assert structure.pos[4].tolist() == _coordinate(1, 0)


def test_dataset_drops_chains_outside_the_length_range(tmp_path):
    _write_chain_set(
        tmp_path,
        [
            _record(name="short", seq="AA"),
            _record(name="middle", seq="AAAA"),
            _record(name="long", seq="AAAAAAAA"),
        ],
    )
    _write_splits(tmp_path, {"train": ["short", "middle", "long"], "validation": [], "test": []})

    dataset = CATHBackbones(tmp_path, min_residues=3, max_residues=4)

    assert dataset.names == ["middle"]
    assert len(dataset) == 1


def test_the_length_range_is_inclusive_at_both_ends(tmp_path):
    _write_chain_set(tmp_path, [_record(name=f"n{r}", seq="A" * r) for r in (2, 3, 4, 5)])
    _write_splits(tmp_path, {"train": ["n2", "n3", "n4", "n5"], "validation": [], "test": []})

    assert CATHBackbones(tmp_path, min_residues=3, max_residues=4).names == ["n3", "n4"]


def test_no_upper_bound_keeps_every_long_chain(tmp_path):
    _write_chain_set(tmp_path, [_record(name=f"n{r}", seq="A" * r) for r in (2, 400)])
    _write_splits(tmp_path, {"train": ["n2", "n400"], "validation": [], "test": []})

    assert CATHBackbones(tmp_path).names == ["n2", "n400"]


def test_dataset_rejects_an_unknown_split(tmp_path):
    _corpus(tmp_path, ["aaa"])

    with pytest.raises(ValueError):
        CATHBackbones(tmp_path, "valid")  # the file calls it "validation"


def test_dataset_rejects_an_empty_length_range(tmp_path):
    _corpus(tmp_path, ["aaa"])

    with pytest.raises(ValueError):
        CATHBackbones(tmp_path, min_residues=10, max_residues=4)


def test_dataset_rejects_a_chain_set_that_is_missing_a_name(tmp_path):
    """A truncated download would otherwise look like a smaller training set."""
    _write_chain_set(tmp_path, [_record(name="aaa")])
    _write_splits(tmp_path, {"train": ["aaa", "bbb"], "validation": [], "test": []})

    with pytest.raises(ValueError, match="bbb"):
        CATHBackbones(tmp_path)


@pytest.mark.parametrize("absent", [CHAIN_SET, CHAIN_SET_SPLITS])
def test_dataset_complains_about_a_missing_file(tmp_path, absent):
    _corpus(tmp_path, ["aaa"])
    (tmp_path / absent).unlink()

    with pytest.raises(FileNotFoundError):
        CATHBackbones(tmp_path)


# ----- the loader it is meant to feed ------------------------------------------------------


def test_the_dataset_collates_with_structure_batch(tmp_path):
    _write_chain_set(
        tmp_path,
        [
            _record(name="aaa", seq="AGW", missing={(0, 3)}),
            _record(name="bbb", seq="AG"),
            _record(name="ccc", seq="AGWA"),
            _record(name="ddd", seq="AG"),
        ],
    )
    _write_splits(tmp_path, {"train": ["aaa", "bbb", "ccc", "ddd"], "validation": [], "test": []})
    dataset = CATHBackbones(tmp_path)

    loader = DataLoader(dataset, batch_size=2, collate_fn=StructureBatch.from_structures)
    batches = list(loader)

    assert len(batches) == 2
    first = batches[0]
    assert isinstance(first, StructureBatch)
    assert first.num_structures == 2
    assert first.pos.shape == (20, 3)  # 3 residues + 2 residues, four atoms each
    assert first.node_mask.shape == (20,)
    assert first.node_mask.sum().item() == 19
    assert first.batch.tolist() == [0] * 12 + [1] * 8


def test_a_shuffled_loader_batches_chains_of_different_lengths(tmp_path):
    """Batching is concatenation, so variable length needs no padding."""
    _write_chain_set(tmp_path, [_record(name=f"n{r}", seq="A" * r) for r in (3, 5, 2, 7)])
    _write_splits(tmp_path, {"train": ["n3", "n5", "n2", "n7"], "validation": [], "test": []})

    torch.manual_seed(0)
    loader = DataLoader(
        CATHBackbones(tmp_path), batch_size=2, shuffle=True, collate_fn=StructureBatch.from_structures
    )

    for batch in loader:
        assert batch.num_structures == 2
        assert batch.pos.shape[0] % 4 == 0
        assert batch.node_mask.shape == (batch.pos.shape[0],)
        assert bool(torch.isfinite(batch.pos).all())


# ----- the downloader ----------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    """Serves the two chain-set files, optionally truncating the body it promised."""

    def __init__(self, payloads: dict[str, bytes], state: dict, *args, short: bool = False, **kwargs):
        self.payloads = payloads
        self.state = state
        self.short = short
        super().__init__(*args, **kwargs)

    def log_message(self, *args):  # keep the test output clean
        pass

    def do_GET(self):  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        name = self.path.rsplit("/", 1)[-1]
        self.state.setdefault("requests", []).append(name)
        if name not in self.payloads:
            self.send_error(404)
            return
        body = self.payloads[name]
        self.send_response(200)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[:-1] if self.short else body)


@contextmanager
def _serving(payloads: dict[str, bytes], *, short: bool = False):
    state: dict = {}
    server = HTTPServer(("127.0.0.1", 0), partial(_Handler, payloads, state, short=short))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _payloads(records: list[dict], splits: dict[str, list[str]]) -> dict[str, bytes]:
    return {
        CHAIN_SET: "".join(json.dumps(r) + "\n" for r in records).encode(),
        CHAIN_SET_SPLITS: json.dumps(splits).encode(),
    }


def test_download_writes_both_files(tmp_path, monkeypatch):
    payloads = _payloads([_record(name="aaa")], {"train": ["aaa"], "validation": [], "test": []})
    with _serving(payloads) as (url, state):
        monkeypatch.setattr(cath, "CHAIN_SET_URL", url)
        returned = download_chain_set(tmp_path)

    assert returned == tmp_path
    assert (tmp_path / CHAIN_SET).read_bytes() == payloads[CHAIN_SET]
    assert (tmp_path / CHAIN_SET_SPLITS).read_bytes() == payloads[CHAIN_SET_SPLITS]
    assert set(state["requests"]) == {CHAIN_SET, CHAIN_SET_SPLITS}


def test_what_it_downloads_is_what_the_dataset_reads(tmp_path, monkeypatch):
    """The downloader and the reader must agree on names, or the pair is useless."""
    records = [_record(name="aaa", seq="AGW"), _record(name="bbb", seq="AG")]
    with _serving(_payloads(records, {"train": ["aaa", "bbb"], "validation": [], "test": []})) as (url, _):
        monkeypatch.setattr(cath, "CHAIN_SET_URL", url)
        download_chain_set(tmp_path)

    assert CATHBackbones(tmp_path).names == ["aaa", "bbb"]


def test_download_leaves_nothing_behind_when_the_body_is_short(tmp_path, monkeypatch):
    """A truncated file must not survive to look like a complete corpus."""
    with _serving(_payloads([_record()], {"train": [], "validation": [], "test": []}), short=True) as (url, _):
        monkeypatch.setattr(cath, "CHAIN_SET_URL", url)
        with pytest.raises(OSError):
            download_chain_set(tmp_path)

    assert not (tmp_path / CHAIN_SET).exists()
    assert list(tmp_path.iterdir()) == []  # no staging file either


def test_download_skips_files_already_there(tmp_path, monkeypatch):
    payloads = _payloads([_record(name="aaa")], {"train": ["aaa"], "validation": [], "test": []})
    (tmp_path / CHAIN_SET).write_bytes(b"mine\n")
    with _serving(payloads) as (url, state):
        monkeypatch.setattr(cath, "CHAIN_SET_URL", url)
        download_chain_set(tmp_path)

    assert (tmp_path / CHAIN_SET).read_bytes() == b"mine\n"
    assert state["requests"] == [CHAIN_SET_SPLITS]


def test_overwrite_replaces_what_is_there(tmp_path, monkeypatch):
    payloads = _payloads([_record(name="aaa")], {"train": ["aaa"], "validation": [], "test": []})
    (tmp_path / CHAIN_SET).write_bytes(b"stale\n")
    with _serving(payloads) as (url, _):
        monkeypatch.setattr(cath, "CHAIN_SET_URL", url)
        download_chain_set(tmp_path, overwrite=True)

    assert (tmp_path / CHAIN_SET).read_bytes() == payloads[CHAIN_SET]


def test_read_splits_drops_entries_that_are_not_splits(tmp_path):
    """The real file carries cath_nodes, a chain-to-topology map, beside the three splits."""
    path = tmp_path / CHAIN_SET_SPLITS
    path.write_text(
        json.dumps({
            "train": ["aaa"],
            "validation": ["bbb"],
            "test": ["ccc"],
            "cath_nodes": {"aaa": ["1.20.5"], "bbb": ["2.60.40"]},
        }),
        encoding="utf-8",
    )

    assert read_splits(path) == {"train": ["aaa"], "validation": ["bbb"], "test": ["ccc"]}


def test_a_non_split_entry_is_not_offered_as_a_split(tmp_path):
    _write_chain_set(tmp_path, [_record(name="aaa")])
    _write_splits(tmp_path, {"train": ["aaa"], "cath_nodes": {"aaa": ["1.20.5"]}})

    with pytest.raises(ValueError, match="not a split"):
        CATHBackbones(tmp_path, "cath_nodes")


def test_read_splits_still_rejects_a_file_that_is_not_an_object(tmp_path):
    path = tmp_path / CHAIN_SET_SPLITS
    path.write_text(json.dumps(["aaa", "bbb"]), encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        read_splits(path)
