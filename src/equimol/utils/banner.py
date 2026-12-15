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

"""The banner every run opens with: the same block art the module headers carry."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

ART: tuple[str, ...] = (
    " █▀▀▀▀ ▄▀▀▀▄ █   █ ▀█▀ █▄ ▄█ ▄▀▀▀▄ █",
    " █▀▀▀  █ ▀▄▀ █   █  █  █ ▀ █ █   █ █",
    " ▀▀▀▀▀  ▀▀ ▀  ▀▀▀  ▀▀▀ ▀   ▀  ▀▀▀  ▀▀▀▀▀",
)

WIDTH = max(len(line) for line in ART)


def banner(*lines: str) -> str:
    """Return the banner, with the version and any ``lines`` of run detail beneath it.

    Takes no colour or terminal width: the art is fixed-width ASCII blocks, and a run's output
    is as often read from a redirected log as from a terminal.
    """
    try:
        release = version("equimol")
    except PackageNotFoundError:  # running from a source tree that was never installed
        release = "unknown"

    rule = "─" * WIDTH
    return "\n".join(["", *ART, rule, f" equimol {release}", *(f" {line}" for line in lines), rule, ""])
