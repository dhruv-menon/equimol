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

import math
from collections.abc import Callable, Iterator
from typing import Any, Protocol, runtime_checkable

import torch

from equimol.diffusion.corruption import q_sample_coordinates
from equimol.diffusion.losses import _backbone_bond_mask, backbone_bond_loss, coordinate_noise_mse
from equimol.diffusion.schedules import DiffusionSchedule
from equimol.graphs.batch import GraphBatch
from equimol.training import to_device

SIGMA_DATA = 9.14
"""Per-coordinate standard deviation of centred protein backbones, in angstroms.

Measured over 300 CATH domains (median 157 residues); the 10-90% range is 6.53 to 12.41.

The forward process assumes unit-variance data. On raw angstroms the signal term dominates for
almost the whole schedule: with the cosine schedule, noise only overtakes signal at t/T = 0.93,
so 93% of training would be spent on structures that are still essentially intact, and the model
would barely see the high-noise regime that sampling has to traverse first. Dividing by this
constant moves the crossover to t/T = 0.50, which is what the schedule was designed for.

One global constant, not one per structure: per-structure normalisation removes size, leaving a
sampler no way to choose the scale for a given chain length.
"""

VALIDATION_SEED = 20261214
"""Fixed seed for the timesteps and noise drawn during evaluate().

Validation loss is an average over randomly drawn noise levels, so resampling it every epoch adds
variance that has nothing to do with the model. Holding the draw fixed makes successive epochs
comparable, which matters because the Trainer selects checkpoints on this number.
"""


@runtime_checkable
class Denoiser(Protocol):
    """What this task requires of a model: predicted noise for a graph at a given timestep.

    Shapes:
        - graph.x: [4R, 3]; t: [B], one timestep per protein
        - output: [4R, 3], the predicted noise, in the same normalised units the task corrupts in

    Predicted noise, not denoised coordinates: the task compares the output with the epsilon it
    added. ``equimol.models.BackboneDenoiser`` reads it from position updates or vector features.
    """

    def __call__(self, graph: GraphBatch, t: torch.Tensor) -> torch.Tensor: ...


def _centre(
    values: torch.Tensor,
    batch_index: torch.Tensor,
    mask: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    """Remove each graph's mean, taken over present nodes only.

    Shapes:
        - values: [N, 3]; batch_index: [N]; mask: [N, 1]; output: [N, 3]

    ``center_coordinates`` does this without a mask, which would let a placeholder coordinate for
    an absent atom pull the whole structure off centre.
    """

    def graph_sum(x: torch.Tensor) -> torch.Tensor:
        totals = torch.zeros(num_graphs, x.shape[-1], dtype=x.dtype, device=x.device)
        return totals.index_add_(0, batch_index, x)

    mean = graph_sum(values * mask) / graph_sum(mask).clamp(min=1.0)  # [num_graphs, 3]
    return values - mean[batch_index]


class BackboneDiffusionTask:
    """Protein backbone denoising diffusion as a training Task.

    The model predicts the noise added to a backbone's atom coordinates. This task owns the
    forward corruption, the timestep draw and the loss; the Trainer owns the optimisation.

    Usage:
        task = BackboneDiffusionTask(featurize, cosine_beta_schedule(1000))
        trainer = Trainer(model, task, optimizer, TrainerConfig(select_metric="denoise_mse"))

    Coordinates are atom-major over the four backbone atoms, matching
    ``equimol.data.cath``: a protein of R residues is [4R, 3] ordered N, CA, C, O within each
    residue. Diffusion runs over all four, not Cα alone, so the model has to learn backbone
    geometry rather than a bead chain.

    Model contract:
        ``model(graph, t) -> [4R, 3]``, the predicted noise rather than denoised coordinates; see
        the Denoiser protocol. The timestep goes to the model rather than into the graph because
        the embedding that encodes it carries weights, and weights outside the model are outside
        the optimizer and the checkpoint. An equivariant backbone satisfies the rest: noise
        rotates with the structure, so a model equivariant in coordinates is equivariant in
        epsilon.

    Graph contract:
        ``featurize(structures)`` is called on ``batch.with_pos(x_t)``, so the graph is built from
        the noisy coordinates. Edges built on clean coordinates would leak the answer at training
        time and be unavailable at sampling time.

    Coordinate scale:
        Coordinates are normalised by ``sigma_data`` before corruption. See SIGMA_DATA for why the
        forward process cannot be run on raw angstroms.

    Missing atoms:
        Real structures lack atoms — terminal oxygens, incomplete residues. Absent atoms carry no
        target, so they are excluded from the loss and from the centre of mass through
        ``node_mask``; leaving them in trains the model towards whatever placeholder they hold.
    """

    def __init__(
        self,
        featurize: Callable[[Any], GraphBatch],
        schedule: DiffusionSchedule,
        *,
        sigma_data: float = SIGMA_DATA,
        center: bool = True,
        bond_loss_weight: float = 0.0,
        bond_min_alpha_bar: float = 0.25,
    ) -> None:
        """Validate and store the task settings.

        Args:
            featurize: Builds a GraphBatch from a StructureBatch. Called once per loss and once
                per evaluation batch, on the batch carrying the noisy coordinates.
            schedule: Beta/alpha schedule defining the forward process.
            sigma_data: Coordinate scale in angstroms. Coordinates are divided by this before
                corruption and predictions are returned to angstroms by multiplying by it, so the
                forward process sees roughly unit-variance data. Record it in the checkpoint:
                sampling must use the same value, and a mismatch yields structures that look
                plausible at the wrong scale.
            center: Remove each protein's centre of mass from the coordinates and the noise,
                over its present atoms only. Without it the model can spend capacity on global
                translations, which carry no conformational information.
            bond_loss_weight: Weight of the optional bond-length loss in angstroms.
            bond_min_alpha_bar: Minimum signal level for the bond-length loss.

        Raises:
            ValueError: If the schedule is empty, its tensors disagree in length, or sigma_data
                is not positive.
        """
        lengths = {len(schedule.betas), len(schedule.alphas), len(schedule.alpha_bars)}
        if len(lengths) != 1:
            raise ValueError(
                "BackboneDiffusionTask expects betas, alphas and alpha_bars of equal length, got "
                f"{len(schedule.betas)}, {len(schedule.alphas)}, {len(schedule.alpha_bars)}"
            )
        if lengths == {0}:
            raise ValueError("BackboneDiffusionTask expects a schedule with at least one timestep")
        if sigma_data <= 0:
            raise ValueError(f"BackboneDiffusionTask expects a positive sigma_data, got {sigma_data}")
        if not math.isfinite(bond_loss_weight) or bond_loss_weight < 0:
            raise ValueError("bond_loss_weight must be finite and non-negative")
        if not 0 < bond_min_alpha_bar <= 1:
            raise ValueError("bond_min_alpha_bar must be in (0, 1]")

        self.featurize = featurize
        self.schedule = schedule
        self.sigma_data = sigma_data
        self.center = center
        self.bond_loss_weight = bond_loss_weight
        self.bond_min_alpha_bar = bond_min_alpha_bar

    def sample_timesteps(
        self,
        num_graphs: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw one timestep per graph, uniformly over the schedule.

        Shapes:
            - output: [num_graphs], integer, each in [0, T).

        One timestep per protein, not per residue or per atom: all 4R atoms of a structure must
        sit at the same noise level, or the model sees a backbone that is partly corrupted and
        partly not, which is a state no sampler ever produces.
        """
        if num_graphs <= 0:
            raise ValueError(f"BackboneDiffusionTask expects non-negative num_graphs, got {num_graphs}")
        return torch.randint(
            0,
            len(self.schedule.alpha_bars),
            (num_graphs,),
            generator=generator,
            device=device,
        )  # [num_graphs]

    def corrupt(
        self,
        x0: torch.Tensor,
        batch_index: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        node_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the forward process: clean coordinates in, noisy coordinates and their noise out.

        Shapes:
            - x0: [4R, 3]; batch_index: [4R]; t: [B]; node_mask: [4R] or None
            - output x_t: [4R, 3]; output noise: [4R, 3]

        x0 arrives in angstroms and is divided by ``sigma_data`` before corruption, so x_t and the
        noise are both returned in normalised units, which is the space the model works in.

        Equation:
            - x0_tilde = (x0 - mu) / sigma_data, where mu is the per-protein mean over present
              atoms
            - eps ~ N(0, I), then projected to zero centre of mass per protein
            - x_t = sqrt(alpha_bar_t) * x0_tilde + sqrt(1 - alpha_bar_t) * eps

        alpha_bar_t is ``schedule.alpha_bars[t]``, one value per protein, broadcast to that
        protein's atoms via ``batch_index`` — that is, gathered as ``alpha_bars[t][batch_index]``
        and reshaped to [4R, 1] so it multiplies every coordinate of the protein equally.

        Args:
            noise: Supply the noise instead of drawing it, to reproduce a specific corruption.
            node_mask: True for atoms present in the structure. Absent atoms are excluded from
                the centre of mass, so a missing oxygen cannot shift the whole protein.
        """
        if x0.ndim != 2 or x0.shape[-1] != 3:
            raise ValueError(f"BackboneDiffusionTask expects x0 with shape [4R, 3], got {tuple(x0.shape)}")
        if batch_index.ndim != 1:
            raise ValueError(f"BackboneDiffusionTask expects batch_index with shape [4R], got {tuple(batch_index.shape)}")
        if batch_index.shape[0] != x0.shape[0]:
            raise ValueError(f"Leading dimension mismatch between x0: {x0.shape[0]} and batch_index: {batch_index.shape[0]}")
        if t.ndim != 1:
            raise ValueError(f"BackboneDiffusionTask expects t with shape [B], got {tuple(t.shape)}")
        if node_mask is not None and (node_mask.ndim != 1 or node_mask.shape[0] != x0.shape[0]):
            raise ValueError("Dimension mismatch between the node_mask and x0")
        if noise is not None and noise.shape != x0.shape:
            raise ValueError("BackboneDiffusionTasks expects noise and x0 to have the same shape")

        mask = (
            torch.ones_like(x0[:, :1])
            if node_mask is None
            else node_mask.unsqueeze(-1).to(x0.dtype)
        )  # [4R, 1]

        x0_tilde = _centre(x0, batch_index, mask, t.shape[0]) if self.center else x0
        x0_tilde = x0_tilde / self.sigma_data * mask

        if noise is None:
            noise = torch.randn(x0.shape, generator=generator, device=x0.device, dtype=x0.dtype)
        if self.center:
            noise = _centre(noise, batch_index, mask, t.shape[0])
        noise = noise * mask

        # Centring is already done, mask and all, so q_sample only gathers alpha_bar per protein
        # and applies the forward process.
        x_t, eps = q_sample_coordinates(
            x0_tilde, t, self.schedule, batch=batch_index, noise=noise, center=False
        )
        return x_t * mask, eps

    def loss(self, model: Denoiser, batch: Any) -> torch.Tensor:
        """Return the noise MSE plus the optional weighted bond-length loss."""
        loss, _ = self.loss_with_metrics(model, batch)
        return loss

    def _bond_supervision(self, batch: Any, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bonds = batch.bond_index
        if bonds is None:
            raise ValueError("The auxiliary bond loss needs bond_index on the training batch")
        dtype = torch.promote_types(batch.pos.dtype, torch.float32)
        alpha_bar = self.schedule.alpha_bars.to(device=batch.pos.device, dtype=dtype)[t][batch.batch]
        return alpha_bar, bonds[:, alpha_bar[bonds[0]] >= self.bond_min_alpha_bar]

    def loss_with_metrics(
        self, model: Denoiser, batch: Any, *, t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the training objective and its unweighted components."""
        if t is None:
            t = self.sample_timesteps(num_graphs=batch.num_structures, device=batch.pos.device)
        batch_index = batch.batch
        x = batch.pos
        node_mask = batch.node_mask
        x_t, eps = self.corrupt(x0=x, batch_index=batch_index, t=t, node_mask=node_mask)
        eps_hat = model(self.featurize(batch.with_pos(x_t)), t)
        noise_mse = coordinate_noise_mse(eps=eps, eps_hat=eps_hat, node_mask=node_mask)
        if not self.bond_loss_weight:
            return noise_mse, {}

        alpha_bar, bonds = self._bond_supervision(batch, t)
        dtype = alpha_bar.dtype
        alpha_bar = alpha_bar.clamp_min(self.bond_min_alpha_bar).unsqueeze(-1)
        x0_hat = (x_t.to(dtype) - (1 - alpha_bar).sqrt() * eps_hat.to(dtype)) / alpha_bar.sqrt()
        bond_loss = backbone_bond_loss(x0_hat * self.sigma_data, x, bonds, node_mask)
        loss = noise_mse + self.bond_loss_weight * bond_loss
        return loss, {"train_noise_mse": noise_mse, "train_bond_loss": bond_loss}

    def accumulated_losses(
        self, model: Denoiser, batches: list[Any], device: torch.device,
    ) -> Iterator[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
        """Weight noise by valid atoms and geometry by supervised bonds across the window."""
        timesteps = [
            self.sample_timesteps(num_graphs=batch.num_structures, device=batch.pos.device) for batch in batches
        ]
        atom_counts = [
            batch.num_atoms if batch.node_mask is None else int(batch.node_mask.sum()) for batch in batches
        ]
        bond_counts = [0] * len(batches)
        if self.bond_loss_weight:
            bond_counts = [
                int(_backbone_bond_mask(self._bond_supervision(batch, t)[1], batch.node_mask).sum())
                for batch, t in zip(batches, timesteps)
            ]
        total_atoms = max(sum(atom_counts), 1)
        total_bonds = max(sum(bond_counts), 1)
        for batch, t, atoms, bonds in zip(batches, timesteps, atom_counts, bond_counts):
            loss, metrics = self.loss_with_metrics(model, to_device(batch, device), t=t.to(device))
            if self.bond_loss_weight:
                noise = metrics["train_noise_mse"] * (atoms / total_atoms)
                bond = metrics["train_bond_loss"] * (bonds / total_bonds)
                yield noise + self.bond_loss_weight * bond, {"train_noise_mse": noise, "train_bond_loss": bond}
            else:
                yield loss * (atoms / total_atoms), {}

    def evaluate(
        self,
        model: Denoiser,
        loader: Any,
        device: torch.device,
    ) -> dict[str, float]:
        """Denoising MSE over the loader, overall and split by noise level.

        Returns:
            {"denoise_mse": float, "denoise_mse_low_t": float, "denoise_mse_high_t": float}

        The split matters: a model can look fine on average while failing at the low noise levels
        that decide final structure quality. Low/high are the bottom and top halves of the
        schedule.

        Timesteps and noise are drawn from a generator seeded with VALIDATION_SEED, so the number
        the Trainer selects on does not move between epochs for reasons unrelated to the model.

        Equation:
            Noise MSE only, with t and eps drawn from a generator seeded with
            VALIDATION_SEED and split by whether t < T/2.

        Raises:
            ValueError: If the loader is empty.
        """
        half = len(self.schedule.alpha_bars) // 2
        generator = torch.Generator(device=device).manual_seed(VALIDATION_SEED)

        error_sum, atom_count = 0.0, 0.0
        low_sum, low_count = 0.0, 0.0
        high_sum, high_count = 0.0, 0.0

        with torch.no_grad():
            for batch in loader:
                batch = to_device(batch, device)
                t = self.sample_timesteps(batch.num_structures, device=device, generator=generator)
                x_t, eps = self.corrupt(
                    x0=batch.pos,
                    batch_index=batch.batch,
                    t=t,
                    generator=generator,
                    node_mask=batch.node_mask,
                )
                eps_hat = model(self.featurize(batch.with_pos(x_t)), t)

                per_atom = (eps_hat - eps).square().sum(dim=-1)  # [4R]
                weights = (
                    torch.ones_like(per_atom)
                    if batch.node_mask is None
                    else batch.node_mask.to(per_atom.dtype)
                )
                # Each atom inherits its protein's noise level, so the split is per protein.
                is_low = (t < half)[batch.batch].to(per_atom.dtype)

                error_sum += float((per_atom * weights).sum())
                atom_count += float(weights.sum())
                low_sum += float((per_atom * weights * is_low).sum())
                low_count += float((weights * is_low).sum())
                high_sum += float((per_atom * weights * (1.0 - is_low)).sum())
                high_count += float((weights * (1.0 - is_low)).sum())

        if atom_count == 0:
            raise ValueError("BackboneDiffusionTask.evaluate got an empty loader, no metrics computed")

        return {
            "denoise_mse": error_sum / atom_count,
            "denoise_mse_low_t": low_sum / low_count if low_count else float("nan"),
            "denoise_mse_high_t": high_sum / high_count if high_count else float("nan"),
        }
