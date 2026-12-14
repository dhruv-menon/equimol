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

"""The evaluation loop of docs/evaluation-protocol.md: score ensembles, with calibration baselines.

A score means nothing without the range it sits in, so this module produces the ceiling and floors
alongside the model's numbers (§8). Everything here is a pure function of coordinates; nothing
samples a model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from statistics import median

import torch

from equimol.data.atlas import AtlasTarget
from equimol.geometry.alignment import superimpose
from equimol.metrics.ensemble import pairwise_rmsd, pca_w2, rmsf, rmsf_correlation

SPREAD_FRAMES = 250
"""Frames used for the pairwise-RMSD comparison on both sides.

The reason is cost alone: pairwise RMSD needs M^2 alignments and M^2 * N memory, which at
M = 1000 is ~7 GB for a 500-residue protein.

It is NOT a fairness correction. Pairwise RMSD is a mean over pairs, so it estimates the same
expected distance however many frames go in; only the variance of that estimate shrinks with
more frames. Capping therefore costs a little precision on the reference side and buys
tractability, and the two sides are kept equal so both carry the same amount of noise.
"""


@dataclass(frozen=True)
class TargetScores:
    """Protocol §6 metrics for one target. RMSF profiles are kept so §7 can pool across targets."""

    chain: str
    num_residues: int
    num_frames: int
    pairwise_rmsd: float
    reference_pairwise_rmsd: float
    mean_rmsf: float
    reference_mean_rmsf: float
    rmsf_r: float
    md_pca_w2: float
    joint_pca_w2: float
    rmsf_profile: torch.Tensor
    reference_rmsf_profile: torch.Tensor
    runtime_seconds: float | None = None

    @property
    def pairwise_rmsd_error(self) -> float:
        """Signed spread error in Å; negative means the ensemble is too tight."""
        return self.pairwise_rmsd - self.reference_pairwise_rmsd


def score_target(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    start: torch.Tensor,
    chain: str = "",
    spread_frames: int = SPREAD_FRAMES,
    runtime_seconds: float | None = None,
) -> TargetScores:
    """Score one predicted ensemble against one reference ensemble.

    Shapes:
        - prediction: [M, N, 3]; reference: [K, N, 3]; start: [N, 3], the structure both are
          aligned onto (protocol §5).

    Both ensembles are superimposed on ``start`` first. RMSF and pairwise RMSD are invariant to
    this, since they superimpose internally, but the PCA metrics are not: two ensembles in
    different global frames are far apart in PCA space for reasons that have nothing to do with
    conformation.
    """
    if start.shape != prediction.shape[1:]:
        raise ValueError(f"start must have shape {tuple(prediction.shape[1:])}, got {tuple(start.shape)}")

    prediction = superimpose(prediction, start)
    reference = superimpose(reference, start)

    predicted_profile = rmsf(prediction)
    reference_profile = rmsf(reference)

    spread = min(spread_frames, len(prediction), len(reference))
    return TargetScores(
        chain=chain,
        num_residues=prediction.shape[1],
        num_frames=len(prediction),
        pairwise_rmsd=pairwise_rmsd(_even_stride(prediction, spread)).item(),
        reference_pairwise_rmsd=pairwise_rmsd(_even_stride(reference, spread)).item(),
        mean_rmsf=predicted_profile.mean().item(),
        reference_mean_rmsf=reference_profile.mean().item(),
        rmsf_r=rmsf_correlation(prediction, reference).item(),
        md_pca_w2=pca_w2(prediction, reference, "reference").item(),
        joint_pca_w2=pca_w2(prediction, reference, "joint").item(),
        rmsf_profile=predicted_profile,
        reference_rmsf_profile=reference_profile,
        runtime_seconds=runtime_seconds,
    )


def _even_stride(frames: torch.Tensor, count: int) -> torch.Tensor:
    """Take ``count`` frames at an even stride, endpoints included."""
    if len(frames) <= count:
        return frames
    return frames[torch.linspace(0, len(frames) - 1, count).round().long()]


@dataclass(frozen=True)
class EvaluationResult:
    """Per-target scores plus the aggregation rules of protocol §7."""

    scores: tuple[TargetScores, ...]

    def __len__(self) -> int:
        return len(self.scores)

    def summary(self) -> dict[str, float]:
        """Medians across targets, plus the two metrics that only exist across targets.

        Protocol §7: the median is the headline for every per-target metric, with the IQR
        reported alongside, and no target weighting or outlier removal. Targets whose RMSF
        correlation is undefined (a flat profile) are dropped from that one aggregate and
        counted in ``rmsf_r_excluded``.
        """
        if not self.scores:
            raise ValueError("Nothing to summarise: no targets were scored")

        correlations = [s.rmsf_r for s in self.scores if not math.isnan(s.rmsf_r)]
        out: dict[str, float] = {"targets": float(len(self.scores))}
        for name in ("pairwise_rmsd", "reference_pairwise_rmsd", "mean_rmsf", "md_pca_w2", "joint_pca_w2"):
            values = [getattr(s, name) for s in self.scores]
            out[name] = median(values)
            out[f"{name}_iqr"] = _iqr(values)
        out["rmsf_r"] = median(correlations) if correlations else float("nan")
        out["rmsf_r_excluded"] = float(len(self.scores) - len(correlations))

        # Across-target metrics: these have no per-target value, so they are computed once here.
        out["pairwise_rmsd_r"] = _pearson(
            [s.pairwise_rmsd for s in self.scores],
            [s.reference_pairwise_rmsd for s in self.scores],
        )
        out["global_rmsf_r"] = _pearson(
            torch.cat([s.rmsf_profile for s in self.scores]).tolist(),
            torch.cat([s.reference_rmsf_profile for s in self.scores]).tolist(),
        )
        runtimes = [s.runtime_seconds for s in self.scores if s.runtime_seconds is not None]
        if runtimes:
            out["runtime_seconds"] = median(runtimes)
        return out

    def rows(self) -> list[dict[str, float | str]]:
        """The full per-target table, which §7 requires so anyone can re-aggregate differently."""
        return [
            {
                "chain": s.chain,
                "residues": s.num_residues,
                "frames": s.num_frames,
                "pairwise_rmsd": s.pairwise_rmsd,
                "reference_pairwise_rmsd": s.reference_pairwise_rmsd,
                "mean_rmsf": s.mean_rmsf,
                "reference_mean_rmsf": s.reference_mean_rmsf,
                "rmsf_r": s.rmsf_r,
                "md_pca_w2": s.md_pca_w2,
                "joint_pca_w2": s.joint_pca_w2,
            }
            for s in self.scores
        ]


def _iqr(values: list[float]) -> float:
    """Interquartile range, the spread §7 asks for next to every median."""
    ordered = sorted(values)
    if len(ordered) < 4:
        return float("nan")
    half = len(ordered) // 2
    return median(ordered[-half:]) - median(ordered[:half])


def _pearson(a: list[float], b: list[float]) -> float:
    """Pearson r, with nan pairs dropped; nan if fewer than two pairs survive or either is flat."""
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if not (math.isnan(x) or math.isnan(y))]
    if len(pairs) < 2:
        return float("nan")
    x = torch.tensor([p[0] for p in pairs], dtype=torch.float64)
    y = torch.tensor([p[1] for p in pairs], dtype=torch.float64)
    x, y = x - x.mean(), y - y.mean()
    if x.norm() == 0 or y.norm() == 0:
        return float("nan")
    return ((x * y).sum() / (x.norm() * y.norm())).item()


def evaluate(
    targets: list[AtlasTarget],
    predictions: dict[str, torch.Tensor],
    num_reference_frames: int = 1000,
    spread_frames: int = SPREAD_FRAMES,
) -> EvaluationResult:
    """Score predicted ensembles for several targets.

    ``predictions`` maps chain id to an [M, N, 3] ensemble. Targets without a prediction raise
    KeyError rather than being skipped: protocol §2 says targets are never dropped for being
    hard, and silently scoring a subset is how that rule gets broken.
    """
    missing = [t.chain for t in targets if t.chain not in predictions]
    if missing:
        raise KeyError(f"No prediction for {len(missing)} target(s): {', '.join(missing[:5])}")

    scores = [
        score_target(
            prediction=predictions[target.chain],
            reference=target.reference(num_reference_frames),
            start=target.structure.pos,
            chain=target.chain,
            spread_frames=spread_frames,
        )
        for target in targets
    ]
    return EvaluationResult(scores=tuple(scores))


# --- Calibration baselines (protocol §8) ----------------------------------------------------------


def ceiling(targets: list[AtlasTarget], num_frames: int = 1000, spread_frames: int = SPREAD_FRAMES) -> EvaluationResult:
    """MD vs MD: replicate 1 against replicates 2 and 3 pooled. The best any model could do.

    This is not zero, and on these trajectories it is not even close to zero, because 100 ns does
    not converge. Any model number must be read against it.
    """
    scores = []
    for target in targets:
        held_out, pooled = target.ceiling_pair(num_frames)
        scores.append(
            score_target(
                prediction=held_out,
                reference=pooled,
                start=target.structure.pos,
                chain=target.chain,
                spread_frames=spread_frames,
            )
        )
    return EvaluationResult(scores=tuple(scores))


def collapsed_floor(
    targets: list[AtlasTarget],
    num_frames: int = 250,
    num_reference_frames: int = 1000,
    spread_frames: int = SPREAD_FRAMES,
) -> EvaluationResult:
    """Floor 1: the input structure repeated. Shows what a mode-collapsed model scores.

    Pairwise RMSD and RMSF are exactly 0, and the RMSF correlation is undefined, so this mostly
    exists to show which metrics a collapsed model can still appear to pass.
    """
    scores = []
    for target in targets:
        repeated = target.structure.pos.expand(num_frames, target.num_residues, 3)
        scores.append(
            score_target(
                prediction=repeated,
                reference=target.reference(num_reference_frames),
                start=target.structure.pos,
                chain=target.chain,
                spread_frames=spread_frames,
            )
        )
    return EvaluationResult(scores=tuple(scores))


def noise_floor(
    targets: list[AtlasTarget],
    num_frames: int = 250,
    num_reference_frames: int = 1000,
    spread_frames: int = SPREAD_FRAMES,
    seed: int = 0,
) -> EvaluationResult:
    """Floor 2: the input structure plus isotropic Gaussian noise, matched to the reference RMSF.

    This is the baseline that matters. It has the right amount of motion and none of the right
    structure, so it scores well on spread metrics and badly on the PCA metrics. A model that
    does not beat it there has learned nothing about conformational structure, whatever its RMSF
    correlation says.

    σ is set so the achieved mean RMSF matches the reference. Because superposition removes part
    of the injected motion, the draw is rescaled by the measured ratio rather than by σ·sqrt(3).
    """
    generator = torch.Generator().manual_seed(seed)
    scores = []
    for target in targets:
        reference = target.reference(num_reference_frames)
        start = target.structure.pos
        wanted = rmsf(reference).mean()

        shape = (num_frames, target.num_residues, 3)
        draw = torch.randn(shape, generator=generator, dtype=start.dtype)
        achieved = rmsf(start + draw).mean()
        noisy = start + draw * (wanted / achieved)

        scores.append(
            score_target(
                prediction=noisy,
                reference=reference,
                start=start,
                chain=target.chain,
                spread_frames=spread_frames,
            )
        )
    return EvaluationResult(scores=tuple(scores))


def with_runtime(result: EvaluationResult, seconds: dict[str, float]) -> EvaluationResult:
    """Attach measured sampling runtimes, which §6 requires next to the quality metrics."""
    return EvaluationResult(
        scores=tuple(replace(s, runtime_seconds=seconds.get(s.chain)) for s in result.scores),
    )
