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

"""Equivariant backbones: one contract, many architectures. See equimol.backbones.base."""

# Importing each model module registers it.
from . import egnn, nequip, painn, painn2  # noqa: F401
from .base import SYMMETRIES, Backbone, BackboneOutput
from .registry import available, build, register

__all__ = ["SYMMETRIES", "Backbone", "BackboneOutput", "available", "build", "register"]
