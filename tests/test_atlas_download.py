"""Tests for equimol.data.atlas's downloader, against a local server rather than ATLAS."""

from __future__ import annotations

import io
import threading
import zipfile
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from equimol.data.atlas import download_target

pytestmark = pytest.mark.metrics


def _archive(names: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, data in names.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


class _Handler(BaseHTTPRequestHandler):
    """Serves one payload, optionally honouring Range, and counts the requests it received."""

    def __init__(self, payload: bytes, state: dict, *args, ranges: bool = True, short: bool = False, **kwargs):
        self.payload = payload
        self.state = state
        self.ranges = ranges
        self.short = short
        super().__init__(*args, **kwargs)

    def log_message(self, *args):  # keep the test output clean
        pass

    def do_GET(self):  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        header = self.headers.get("Range")
        self.state["requests"] = self.state.get("requests", 0) + 1
        if header and not self.ranges:
            self.send_error(416)
            return
        if header:
            start, end = header.removeprefix("bytes=").split("-")
            lo, hi = int(start), int(end)
            chunk = self.payload[lo : hi + 1]
            if self.short:
                chunk = chunk[:-1]  # advertise the full span, deliver one byte less
            self.send_response(206)
            self.send_header("content-range", f"bytes {lo}-{hi}/{len(self.payload)}")
            self.send_header("content-length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        self.send_response(200)
        self.send_header("content-length", str(len(self.payload)))
        self.end_headers()
        self.wfile.write(self.payload)


@pytest.fixture
def server():
    """Start a local HTTP server; yields (base_url, state) where state counts requests."""
    started = []

    def start(payload: bytes, ranges: bool = True, short: bool = False):
        state: dict = {}
        handler = partial(_Handler, payload, state, ranges=ranges, short=short)
        httpd = HTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        started.append(httpd)
        return f"http://127.0.0.1:{httpd.server_port}", state

    yield start
    for httpd in started:
        httpd.shutdown()


def _download(monkeypatch, url: str, root: Path, **kwargs) -> Path:
    monkeypatch.setattr("equimol.data.atlas.ATLAS_API", url)
    return download_target("1abc_A", root, **kwargs)


def test_segmented_download_reassembles_the_archive(tmp_path, server, monkeypatch):
    payload = _archive({"1abc_A.pdb": b"x" * 5000, "README.txt": b"notes"})
    url, state = server(payload)
    out = _download(monkeypatch, url, tmp_path, segments=4)
    assert (out / "1abc_A.pdb").read_bytes() == b"x" * 5000
    assert state["requests"] == 5  # one size probe, then four ranges


def test_single_segment_makes_one_request(tmp_path, server, monkeypatch):
    payload = _archive({"1abc_A.pdb": b"y" * 100})
    url, state = server(payload)
    out = _download(monkeypatch, url, tmp_path, segments=1)
    assert (out / "1abc_A.pdb").read_bytes() == b"y" * 100
    assert state["requests"] == 1


def test_falls_back_to_one_request_when_ranges_are_refused(tmp_path, server, monkeypatch):
    # Not every mirror serves ranges; the loader must still work, just slower.
    payload = _archive({"1abc_A.pdb": b"z" * 2048})
    url, _ = server(payload, ranges=False)
    out = _download(monkeypatch, url, tmp_path, segments=4)
    assert (out / "1abc_A.pdb").read_bytes() == b"z" * 2048


def test_segments_cover_the_payload_exactly(tmp_path, server, monkeypatch):
    # A size that does not divide by the segment count: the last span must absorb the remainder.
    payload = _archive({"1abc_A.pdb": bytes(range(256)) * 13})
    url, _ = server(payload)
    out = _download(monkeypatch, url, tmp_path, segments=3)
    assert (out / "1abc_A.pdb").read_bytes() == bytes(range(256)) * 13


def test_existing_directory_is_not_refetched(tmp_path, server, monkeypatch):
    payload = _archive({"1abc_A.pdb": b"first"})
    url, state = server(payload)
    _download(monkeypatch, url, tmp_path, segments=2)
    before = state["requests"]
    _download(monkeypatch, url, tmp_path, segments=2)
    assert state["requests"] == before


def test_overwrite_refetches(tmp_path, server, monkeypatch):
    payload = _archive({"1abc_A.pdb": b"first"})
    url, state = server(payload)
    _download(monkeypatch, url, tmp_path, segments=2)
    before = state["requests"]
    _download(monkeypatch, url, tmp_path, segments=2, overwrite=True)
    assert state["requests"] > before


def test_a_failed_download_leaves_no_directory(tmp_path, monkeypatch):
    # The skip-check keys on the directory existing, so a partial fetch must not create one.
    monkeypatch.setattr("equimol.data.atlas.ATLAS_API", "http://127.0.0.1:9")  # discard port
    with pytest.raises(Exception):  # noqa: B017 - any transport error is acceptable here
        download_target("1abc_A", tmp_path, segments=2)
    assert not (tmp_path / "1abc_A").exists()
    assert list(tmp_path.iterdir()) == []


def test_a_truncated_transfer_is_caught_before_extraction(tmp_path, server, monkeypatch):
    # A short range reply would otherwise surface as a confusing zip error, or worse, a zip that
    # happens to still open. The assembled size is checked against the advertised one instead.
    payload = _archive({"1abc_A.pdb": b"q" * 4096})
    url, _ = server(payload, short=True)
    with pytest.raises(OSError, match="expected .* bytes, assembled"):
        _download(monkeypatch, url, tmp_path, segments=4)
    assert not (tmp_path / "1abc_A").exists()


def test_rejects_a_bad_chain_id(tmp_path):
    with pytest.raises(ValueError, match="ATLAS chain id"):
        download_target("../etc", tmp_path)


def test_rejects_zero_segments(tmp_path):
    with pytest.raises(ValueError, match="segments must be at least 1"):
        download_target("1abc_A", tmp_path, segments=0)


def test_refuses_an_archive_member_that_escapes(tmp_path, server, monkeypatch):
    payload = _archive({"../escaped.txt": b"bad"})
    url, _ = server(payload)
    with pytest.raises(ValueError, match="outside the destination"):
        _download(monkeypatch, url, tmp_path, segments=2)
    assert not (tmp_path / "escaped.txt").exists()
