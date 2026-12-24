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

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainerConfig:
    """Training-loop settings shared by every task.

    Model, optimizer and task settings live in their own configs.

    Attributes:
        epochs: Total epochs to train (also the target when resuming).
        checkpoint_path: Best checkpoint path; the last one goes to
            <stem>.last.pt next to it.
        eval_every: Validate every N epochs, and always after the last epoch.
        select_metric: Key of Task.evaluate()'s dict used to pick the best
            checkpoint and drive ReduceLROnPlateau. Lower is better.
        grad_clip: Max global gradient norm, or None for no clipping.
        ema_decay: Exponential-moving-average decay of the weights in (0, 1),
            or None to disable. Typical: 0.99-0.999.
        accumulation_steps: Maximum number of microbatches per optimizer update.
    """

    epochs: int
    checkpoint_path: str | Path
    eval_every: int = 1
    select_metric: str = "loss"
    grad_clip: float | None = None
    ema_decay: float | None = None
    accumulation_steps: int = 1

    def __post_init__(self) -> None:
        """Validate the settings and normalise checkpoint_path to a Path."""
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        if self.eval_every <= 0:
            raise ValueError(f"eval_every must be positive, got {self.eval_every}")
        if type(self.accumulation_steps) is not int or self.accumulation_steps < 1:
            raise ValueError("accumulation_steps must be a positive integer")
        if self.grad_clip is not None and self.grad_clip <= 0:
            raise ValueError(f"if grad_clip is enabled, it must be positive, got {self.grad_clip}")
        if self.ema_decay is not None and not 0 < self.ema_decay < 1:
            raise ValueError(f"if ema_decay is enabled, it must be in (0, 1), got {self.ema_decay}")
        self.checkpoint_path = Path(self.checkpoint_path)


@dataclass
class FitResult:
    """Result of Trainer.fit().

    Attributes:
        best_metric: Best (lowest) value of select_metric seen in validation.
        best_epoch: Epoch at which best_metric was reached.
        history: One dict per validation, in order:
            {"epoch": int, "train_loss": float, **metrics_from_task_evaluate,
             "wall_time": float}
        wall_time: Seconds spent in fit(), including validation and checkpointing,
            summed over resumed runs.
    """

    best_metric: float
    best_epoch: int
    history: list[dict[str, float]] = field(default_factory=list)
    wall_time: float = 0.0
