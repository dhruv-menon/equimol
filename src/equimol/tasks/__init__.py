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

"""Training tasks: the science that plugs into equimol.training.Trainer.

Each task implements the equimol.training.Task protocol (loss + evaluate):
how a batch becomes a loss, and how a loader becomes validation metrics.
The Trainer stays generic; everything about energies, forces, properties or
noise lives here.
"""

from .backbone_diffusion import BackboneDiffusionTask, Denoiser
from .energy_force import EnergyForceTask, forces_from_energy

__all__ = [
    "BackboneDiffusionTask",
    "Denoiser",
    "EnergyForceTask",
    "forces_from_energy",
]
