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

"""Equivariant graph neural networks for molecules and proteins.

Conventions used throughout the package:

- invariant node features: h with shape [N, F]
- equivariant coordinates: x with shape [N, 3]
- directed graph edges: edge_index with shape [2, E]
- graph membership: batch with shape [N]

Submodules hold the rest: equimol.layers (building blocks), equimol.data
(datasets and batching), equimol.diffusion, equimol.geometry, equimol.features.
"""

from .graphs import fully_connected_edges, knn_graph, radius_graph
from .models import (
    AttentiveEGNNBackbone,
    BackboneDenoiser,
    AttentiveEGNNRegressor,
    EGNNBackbone,
    EGNNCoordinateDenoiser,
    EGNNRegressor,
    IrrepEGNNRegressor,
    VectorEGNNCoordinateDenoiser,
    VectorEGNNRegressor,
)
from .tasks import BackboneDiffusionTask, EnergyForceTask
from .training import Task, Trainer, TrainerConfig

__all__ = [
    "AttentiveEGNNBackbone",
    "BackboneDenoiser",
    "BackboneDiffusionTask",
    "AttentiveEGNNRegressor",
    "EGNNBackbone",
    "EGNNCoordinateDenoiser",
    "EGNNRegressor",
    "EnergyForceTask",
    "IrrepEGNNRegressor",
    "Task",
    "Trainer",
    "TrainerConfig",
    "VectorEGNNCoordinateDenoiser",
    "VectorEGNNRegressor",
    "fully_connected_edges",
    "knn_graph",
    "radius_graph",
]
