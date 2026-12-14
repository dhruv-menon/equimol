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

"""Evaluation metrics. Pure functions on tensors: no models, no datasets."""

from .evaluate import (
    EvaluationResult,
    TargetScores,
    ceiling,
    collapsed_floor,
    evaluate,
    noise_floor,
    score_target,
    with_runtime,
)
from .ensemble import pairwise_rmsd, pca_projection, pca_w2, rmsf, rmsf_correlation

__all__ = [
    "ceiling",
    "collapsed_floor",
    "evaluate",
    "EvaluationResult",
    "noise_floor",
    "score_target",
    "TargetScores",
    "with_runtime",
    "pairwise_rmsd",
    "pca_projection",
    "pca_w2",
    "rmsf",
    "rmsf_correlation",
]
