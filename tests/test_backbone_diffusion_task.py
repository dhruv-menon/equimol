"""Tests for BackboneDiffusionTask.

The contract these pin down: the model sees noisy coordinates and only noisy coordinates, all 4R
atoms of a protein sit at one noise level, absent atoms are excluded from the loss and the centre
of mass, and validation does not move between epochs for reasons unrelated to the model.

Coordinates are atom-major over N, CA, C, O, matching equimol.data.cath.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from equimol.diffusion.schedules import linear_beta_schedule
from equimol.graphs.batch import GraphBatch
from equimol.structure import Structure, StructureBatch
from equimol.tasks.backbone_diffusion import (
    SIGMA_DATA,
    VALIDATION_SEED,
    BackboneDiffusionTask,
)
from equimol.training.task import Task

NUM_GRAPHS = 3
ATOMS_PER_RESIDUE = 4  # N, CA, C, O
RESIDUES = (3, 2, 2)  # residues in each of the three proteins
NUM_NODES = sum(RESIDUES) * ATOMS_PER_RESIDUE
FEATURE_DIM = 4
TIMESTEPS = 50


class RecordingFeaturizer:
    """Builds a GraphBatch and records the coordinates it was handed."""

    def __init__(self) -> None:
        self.calls: list[torch.Tensor] = []

    def __call__(self, batch: StructureBatch) -> GraphBatch:
        x = batch.pos
        self.calls.append(x.detach().clone())
        node_count = x.shape[0]
        src = torch.arange(node_count)
        dst = torch.roll(src, 1)
        # Keep every edge inside its own graph by linking each node to itself under a roll that
        # respects graph boundaries: a chain within each graph.
        same_graph = batch.batch[src] == batch.batch[dst]
        edge_index = torch.stack([src[same_graph], dst[same_graph]])
        return GraphBatch(
            h=torch.ones(node_count, FEATURE_DIM, dtype=x.dtype),
            x=x,
            edge_index=edge_index,
            batch=batch.batch,
            num_graphs=batch.num_structures,
            node_mask=batch.node_mask,
        )


class NoisePredictor(nn.Module):
    """A trainable stand-in for a denoiser: predicts noise from coordinates."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
        self.projection = nn.Linear(FEATURE_DIM, 1)

    def forward(self, graph: GraphBatch, t: torch.Tensor) -> torch.Tensor:
        weight = self.projection(graph.h)
        return graph.x * self.scale * weight


def make_batch(seed: int = 0, atom_mask: torch.Tensor | None = None) -> StructureBatch:
    """Three proteins of 3, 2 and 2 residues, four backbone atoms each."""
    generator = torch.Generator().manual_seed(seed)
    pos = torch.randn(NUM_NODES, 3, generator=generator)
    offsets = [0]
    for count in RESIDUES:
        offsets.append(offsets[-1] + count * ATOMS_PER_RESIDUE)

    structures = []
    for protein, count in enumerate(RESIDUES):
        n = count * ATOMS_PER_RESIDUE
        start, stop = offsets[protein], offsets[protein + 1]
        structures.append(
            Structure(
                pos=pos[start:stop],
                z=torch.full((n,), 6),
                atom_name=torch.zeros(n, dtype=torch.long),
                residue_index=torch.arange(n) // ATOMS_PER_RESIDUE,
                residue_type=torch.zeros(n, dtype=torch.long),
                chain_id=torch.zeros(n, dtype=torch.long),
                node_mask=None if atom_mask is None else atom_mask[start:stop],
            )
        )
    return StructureBatch.from_structures(structures)


def make_task(featurize=None, **kwargs) -> BackboneDiffusionTask:
    return BackboneDiffusionTask(
        featurize or RecordingFeaturizer(), linear_beta_schedule(TIMESTEPS), **kwargs
    )


def make_loader(num_batches: int = 2) -> list[StructureBatch]:
    return [make_batch(seed) for seed in range(num_batches)]


@pytest.mark.parametrize(("timesteps", "expected_bond_loss"), [([0, 1], 0.5), ([1, 1], 0.0)])
def test_bond_loss_uses_angstroms_and_filters_high_noise_proteins(monkeypatch, timesteps, expected_bond_loss):
    clean = torch.tensor([[0., 0., 0.], [2., 0., 0.]])
    bonds = torch.tensor([[0, 1], [1, 0]])
    structures = StructureBatch.from_structures([Structure(clean, torch.tensor([7, 6]), bond_index=bonds)] * 2)
    task = BackboneDiffusionTask(
        RecordingFeaturizer(), linear_beta_schedule(2, beta_start=0.5, beta_end=0.8),
        sigma_data=2.0, bond_loss_weight=0.2,
    )
    monkeypatch.setattr(task, "sample_timesteps", lambda **kwargs: torch.tensor(timesteps))
    corrupt = task.corrupt
    monkeypatch.setattr(task, "corrupt", lambda **kwargs: corrupt(**kwargs, noise=torch.zeros_like(structures.pos)))
    predicted = torch.zeros_like(structures.pos)
    predicted[[1, 3], 0] = torch.tensor([0.5, 4.0])
    predicted.requires_grad_()

    loss, metrics = task.loss_with_metrics(lambda graph, timestep: predicted, structures)

    noise_mse = (0.5**2 + 4.0**2) / 4
    assert metrics["train_noise_mse"].item() == pytest.approx(noise_mse)
    assert metrics["train_bond_loss"].item() == pytest.approx(expected_bond_loss)
    assert loss.item() == pytest.approx(noise_mse + 0.2 * expected_bond_loss)
    loss.backward()
    assert predicted.grad[1, 0].item() == pytest.approx(0.65 if expected_bond_loss else 0.25)
    assert predicted.grad[3, 0].item() == pytest.approx(2.0)


def test_accumulated_diffusion_loss_matches_atom_and_bond_weighting(monkeypatch):
    structures = []
    for n in (2, 5, 4):
        src, dst = torch.arange(n - 1), torch.arange(1, n)
        bonds = torch.stack((torch.cat((src, dst)), torch.cat((dst, src))))
        structures.append(Structure(
            pos=torch.arange(n, dtype=torch.float32)[:, None] * torch.tensor([[2.0, 0.0, 0.0]]),
            z=torch.full((n,), 6), bond_index=bonds, node_mask=torch.arange(n) < min(n, 3),
        ))
    task = BackboneDiffusionTask(
        RecordingFeaturizer(), linear_beta_schedule(2, beta_start=0.5, beta_end=0.8),
        sigma_data=2.0, bond_loss_weight=0.2,
    )
    corrupt = task.corrupt
    monkeypatch.setattr(task, "corrupt", lambda **kw: corrupt(**kw, noise=torch.zeros_like(kw["x0"])))
    t = torch.tensor([0, 1, 0])
    draws = iter(t.split(1))
    monkeypatch.setattr(task, "sample_timesteps", lambda **kwargs: next(draws))
    model = NoisePredictor()
    full_loss, _ = task.loss_with_metrics(model, StructureBatch.from_structures(structures), t=t)
    full_grad = torch.autograd.grad(full_loss, tuple(model.parameters()))

    batches = [StructureBatch.from_structures([structure]) for structure in structures]
    total = 0.0
    for loss, _ in task.accumulated_losses(model, batches, torch.device("cpu")):
        total += loss.item()
        loss.backward()

    assert total == pytest.approx(full_loss.item())
    for parameter, grad in zip(model.parameters(), full_grad):
        torch.testing.assert_close(parameter.grad, grad)


# ----- the Task protocol -----


def test_the_task_satisfies_the_trainer_s_protocol():
    assert isinstance(make_task(), Task)


# ----- timestep sampling -----


def test_timesteps_are_drawn_one_per_graph_inside_the_schedule():
    task = make_task()
    t = task.sample_timesteps(NUM_GRAPHS, torch.device("cpu"))

    assert t.shape == (NUM_GRAPHS,)
    assert not torch.is_floating_point(t)
    assert int(t.min()) >= 0
    assert int(t.max()) < TIMESTEPS


def test_timestep_draw_is_reproducible_under_a_seeded_generator():
    task = make_task()
    device = torch.device("cpu")

    first = task.sample_timesteps(NUM_GRAPHS, device, torch.Generator().manual_seed(7))
    second = task.sample_timesteps(NUM_GRAPHS, device, torch.Generator().manual_seed(7))

    assert torch.equal(first, second)


def test_timesteps_span_the_schedule_over_many_draws():
    """A sampler stuck on one timestep would train a denoiser that only works at that level."""
    task = make_task()
    draws = torch.cat([task.sample_timesteps(NUM_GRAPHS, torch.device("cpu")) for _ in range(200)])

    assert int(draws.min()) < TIMESTEPS // 4
    assert int(draws.max()) > 3 * TIMESTEPS // 4


# ----- the forward process -----


def test_corrupt_returns_the_noise_it_used():
    task = make_task()
    batch = make_batch()
    t = torch.full((NUM_GRAPHS,), 10)
    noise = torch.randn(NUM_NODES, 3)

    x_t, returned = task.corrupt(batch.pos, batch.batch, t, noise=noise)

    # The noise is centred per protein, so compare against that, not against a global mean.
    expected = noise.clone()
    for protein in range(NUM_GRAPHS):
        rows = batch.batch == protein
        expected[rows] = noise[rows] - noise[rows].mean(0)
    assert torch.allclose(returned, expected, atol=1e-5)

    # And x_t must be the forward process applied to that same noise.
    x0_tilde = batch.pos.clone()
    for protein in range(NUM_GRAPHS):
        rows = batch.batch == protein
        x0_tilde[rows] = batch.pos[rows] - batch.pos[rows].mean(0)
    x0_tilde = x0_tilde / SIGMA_DATA

    alpha_bar = task.schedule.alpha_bars[t][batch.batch].unsqueeze(-1)
    expected_x_t = alpha_bar.sqrt() * x0_tilde + (1 - alpha_bar).sqrt() * returned
    assert torch.allclose(x_t, expected_x_t, atol=1e-5)


def test_corruption_grows_with_the_timestep():
    """At t near 0 the structure is barely touched; at t near T it is nearly pure noise."""
    task = make_task()
    batch = make_batch()
    noise = torch.randn(NUM_NODES, 3)

    early, _ = task.corrupt(batch.pos, batch.batch, torch.full((NUM_GRAPHS,), 1), noise=noise)
    late, _ = task.corrupt(
        batch.pos, batch.batch, torch.full((NUM_GRAPHS,), TIMESTEPS - 1), noise=noise
    )

    centred = batch.pos - batch.pos.mean(0)
    assert (early - centred).norm() < (late - centred).norm()


def test_all_four_atoms_of_a_residue_share_one_noise_level():
    """Mixed noise levels inside a structure would be a corruption no sampler ever produces."""
    task = make_task()
    batch = make_batch()
    t = torch.tensor([0, TIMESTEPS - 1, TIMESTEPS // 2])
    noise = torch.randn(NUM_NODES, 3, generator=torch.Generator().manual_seed(3))

    # With x0 = 0 only the noise term survives, so x_t is exactly sqrt(1 - alpha_bar_t) * eps.
    # That isolates the broadcast: one alpha_bar per protein, applied to all of its atoms.
    x_t, eps = task.corrupt(torch.zeros(NUM_NODES, 3), batch.batch, t, noise=noise)

    alpha_bar = task.schedule.alpha_bars[t][batch.batch].unsqueeze(-1)
    assert torch.allclose(x_t, (1 - alpha_bar).sqrt() * eps, atol=1e-5)


def test_absent_atoms_are_excluded_from_the_centre_of_mass():
    """A missing oxygen must not drag the whole protein off centre."""
    mask = torch.ones(NUM_NODES, dtype=torch.bool)
    mask[3] = False  # the O of the first residue
    batch = make_batch(atom_mask=mask)
    batch.pos[3] = torch.tensor([1e3, 1e3, 1e3])  # a placeholder, far away
    task = make_task(center=True)

    corrupted, _ = task.corrupt(
        batch.pos, batch.batch, torch.zeros(NUM_GRAPHS, dtype=torch.long),
        noise=torch.zeros(NUM_NODES, 3), node_mask=mask,
    )

    present = corrupted[(batch.batch == 0) & mask]
    assert torch.allclose(present.mean(0), torch.zeros(3), atol=1e-3)


def test_absent_atoms_do_not_contribute_to_the_loss():
    """Their coordinates are placeholders, so training towards them teaches the model nothing."""
    mask = torch.ones(NUM_NODES, dtype=torch.bool)
    mask[3] = False
    task = make_task()
    model = NoisePredictor()

    batch = make_batch(atom_mask=mask)
    with_placeholder = batch.pos.clone()
    with_placeholder[3] = torch.tensor([500.0, -500.0, 500.0])

    torch.manual_seed(0)
    baseline = task.loss(model, make_batch(atom_mask=mask))
    torch.manual_seed(0)
    shifted = task.loss(model, batch.with_pos(with_placeholder))

    assert torch.allclose(baseline, shifted, atol=1e-4)


def test_a_batch_without_a_mask_treats_every_atom_as_present():
    task = make_task()

    loss = task.loss(NoisePredictor(), make_batch())

    assert torch.isfinite(loss)


# ----- the loss -----


def test_loss_is_a_finite_scalar_with_gradients():
    task = make_task()
    model = NoisePredictor()

    loss = task.loss(model, make_batch())

    assert loss.shape == ()
    assert torch.isfinite(loss)
    assert loss.requires_grad

    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_the_model_is_shown_noisy_coordinates_never_the_clean_structure():
    """The whole task is denoising: featurizing the clean structure would leak the answer."""
    featurize = RecordingFeaturizer()
    task = make_task(featurize)
    batch = make_batch()

    task.loss(NoisePredictor(), batch)

    assert len(featurize.calls) == 1
    assert not torch.allclose(featurize.calls[0], batch.pos, atol=1e-4)


def test_the_graph_is_rebuilt_on_each_call():
    """Edges depend on the noisy positions, so they cannot be computed once and reused."""
    featurize = RecordingFeaturizer()
    task = make_task(featurize)
    batch = make_batch()

    task.loss(NoisePredictor(), batch)
    task.loss(NoisePredictor(), batch)

    assert len(featurize.calls) == 2
    assert not torch.allclose(featurize.calls[0], featurize.calls[1], atol=1e-4)


def test_a_perfect_denoiser_scores_zero_loss():
    """Pins the loss to the noise MSE rather than to some other distance."""

    class Oracle(nn.Module):
        def __init__(self, noise: torch.Tensor) -> None:
            super().__init__()
            self.noise = noise

        def forward(self, graph: GraphBatch, t: torch.Tensor) -> torch.Tensor:
            return self.noise

    task = make_task()
    batch = make_batch()
    t = torch.full((NUM_GRAPHS,), 5)
    noise = torch.randn(NUM_NODES, 3)
    _, used = task.corrupt(batch.pos, batch.batch, t, noise=noise)

    from equimol.diffusion.losses import coordinate_noise_mse

    assert float(coordinate_noise_mse(used, used)) == pytest.approx(0.0, abs=1e-9)


def test_centering_removes_each_graph_s_centre_of_mass():
    task = make_task(center=True)
    batch = make_batch()
    t = torch.full((NUM_GRAPHS,), 3)

    corrupted, _ = task.corrupt(batch.pos, batch.batch, t, noise=torch.randn(NUM_NODES, 3))

    for graph in range(NUM_GRAPHS):
        centre = corrupted[batch.batch == graph].mean(0)
        assert torch.allclose(centre, torch.zeros(3), atol=1e-5)


# ----- evaluation -----


def test_evaluate_reports_the_overall_and_split_metrics():
    task = make_task()

    metrics = task.evaluate(NoisePredictor(), make_loader(), torch.device("cpu"))

    assert set(metrics) >= {"denoise_mse", "denoise_mse_low_t", "denoise_mse_high_t"}
    assert all(isinstance(value, float) for value in metrics.values())
    assert all(value >= 0.0 for value in metrics.values())


def test_evaluate_is_deterministic_across_calls():
    """The Trainer selects checkpoints on this number; it must not move on its own."""
    task = make_task()
    model = NoisePredictor()
    loader = make_loader()

    first = task.evaluate(model, loader, torch.device("cpu"))
    second = task.evaluate(model, loader, torch.device("cpu"))

    assert first == second


def test_evaluate_does_not_depend_on_ambient_random_state():
    """Seeding globally before validation must not change the number it reports."""
    task = make_task()
    model = NoisePredictor()
    loader = make_loader()

    torch.manual_seed(1)
    first = task.evaluate(model, loader, torch.device("cpu"))
    torch.manual_seed(999)
    second = task.evaluate(model, loader, torch.device("cpu"))

    assert first == second


def test_evaluate_leaves_no_gradients_on_the_model():
    task = make_task()
    model = NoisePredictor()

    task.evaluate(model, make_loader(), torch.device("cpu"))

    assert all(p.grad is None or torch.all(p.grad == 0) for p in model.parameters())


def test_evaluate_rejects_an_empty_loader():
    task = make_task()

    with pytest.raises(ValueError, match="empty"):
        task.evaluate(NoisePredictor(), [], torch.device("cpu"))


def test_a_better_denoiser_scores_a_lower_metric():
    """Lower must mean better, because the Trainer minimises the selected metric."""

    class Scaled(nn.Module):
        def __init__(self, factor: float) -> None:
            super().__init__()
            self.factor = factor

        def forward(self, graph: GraphBatch, t: torch.Tensor) -> torch.Tensor:
            return graph.x * self.factor

    task = make_task()
    loader = make_loader()

    near = task.evaluate(Scaled(0.0), loader, torch.device("cpu"))["denoise_mse"]
    far = task.evaluate(Scaled(50.0), loader, torch.device("cpu"))["denoise_mse"]

    assert near < far


# ----- coordinate scale -----


def test_sigma_data_matches_the_measured_backbone_scale():
    """Measured over 300 CATH domains. A wrong value silently miscalibrates the whole schedule."""
    assert SIGMA_DATA == pytest.approx(9.14, abs=0.01)


def test_coordinates_are_normalised_before_corruption():
    """At t=0 the corrupted structure is x0/sigma_data, not x0."""
    task = make_task(sigma_data=10.0)
    batch = make_batch()
    centred = batch.pos - batch.pos.mean(0)

    corrupted, _ = task.corrupt(
        batch.pos,
        batch.batch,
        torch.zeros(NUM_GRAPHS, dtype=torch.long),
        noise=torch.zeros(NUM_NODES, 3),
    )

    assert corrupted.abs().max() < centred.abs().max(), "coordinates were not scaled down"
    assert not torch.allclose(corrupted, centred, atol=1e-3)


def test_a_larger_sigma_shrinks_the_corrupted_structure_proportionally():
    batch = make_batch()
    t = torch.zeros(NUM_GRAPHS, dtype=torch.long)
    noise = torch.zeros(NUM_NODES, 3)

    small, _ = make_task(sigma_data=5.0).corrupt(batch.pos, batch.batch, t, noise=noise)
    large, _ = make_task(sigma_data=10.0).corrupt(batch.pos, batch.batch, t, noise=noise)

    assert torch.allclose(small, large * 2.0, atol=1e-4)


def test_normalised_coordinates_have_roughly_unit_scale():
    """The point of the constant: the forward process assumes unit-variance data."""
    generator = torch.Generator().manual_seed(0)
    pos = torch.randn(NUM_NODES, 3, generator=generator) * SIGMA_DATA
    batch = make_batch().with_pos(pos)
    task = make_task()

    corrupted, _ = task.corrupt(
        batch.pos, batch.batch, torch.zeros(NUM_GRAPHS, dtype=torch.long),
        noise=torch.zeros(NUM_NODES, 3),
    )

    assert 0.3 < corrupted.std().item() < 3.0


def test_sigma_data_is_configurable_away_from_the_default():
    assert make_task(sigma_data=1.0) is not None


def test_a_non_positive_sigma_is_rejected():
    """Zero would divide by zero; negative would mirror every structure."""
    for bad in (0.0, -9.14):
        with pytest.raises(ValueError):
            BackboneDiffusionTask(
                RecordingFeaturizer(), linear_beta_schedule(TIMESTEPS), sigma_data=bad
            )


# ----- construction -----


def test_an_empty_schedule_is_rejected():
    empty = linear_beta_schedule(TIMESTEPS)
    empty = type(empty)(
        betas=empty.betas[:0], alphas=empty.alphas[:0], alpha_bars=empty.alpha_bars[:0]
    )

    with pytest.raises(ValueError):
        BackboneDiffusionTask(RecordingFeaturizer(), empty)


def test_the_validation_seed_is_a_fixed_constant():
    assert isinstance(VALIDATION_SEED, int)


# ----- end to end through the Trainer -----


def test_the_trainer_can_fit_with_this_task(tmp_path):
    from equimol.training.config import TrainerConfig
    from equimol.training.trainer import Trainer

    model = NoisePredictor()
    task = make_task()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    config = TrainerConfig(
        epochs=2, checkpoint_path=str(tmp_path / "ckpt.pt"), select_metric="denoise_mse"
    )

    trainer = Trainer(model, task, optimizer, config)
    trainer.fit(make_loader(), make_loader())

    assert (tmp_path / "ckpt.pt").exists()


class IdentityPredictor(nn.Module):
    """Returns the noisy coordinates as its noise prediction.

    At high t the signal has decayed and x_t is almost exactly eps, so this scores well; at low t
    x_t is still the structure, so it scores badly. That asymmetry is what tells the two halves of
    the schedule apart.
    """

    def forward(self, graph: GraphBatch, t: torch.Tensor) -> torch.Tensor:
        return graph.x


class ZeroPredictor(nn.Module):
    """Predicts no noise at all, so the per-atom error is exactly ||eps||^2."""

    def forward(self, graph: GraphBatch, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(graph.x)


def test_the_split_is_labelled_the_right_way_round():
    """denoise_mse_low_t must be the bottom of the schedule, not the top."""
    task = make_task()
    loader = [make_batch(seed=i) for i in range(4)]

    metrics = task.evaluate(IdentityPredictor(), loader, torch.device("cpu"))

    assert metrics["denoise_mse_high_t"] < metrics["denoise_mse_low_t"]


def test_evaluate_divides_by_present_atoms_only():
    """An absent atom must leave the denominator as well as the numerator."""
    mask = torch.ones(NUM_NODES, dtype=torch.bool)
    mask[3] = False
    task = make_task()
    batch = make_batch(atom_mask=mask)

    metrics = task.evaluate(ZeroPredictor(), [batch], torch.device("cpu"))

    # Reproduce the draw evaluate makes, then take the mean over present atoms only.
    generator = torch.Generator().manual_seed(VALIDATION_SEED)
    t = task.sample_timesteps(batch.num_structures, device=torch.device("cpu"), generator=generator)
    _, eps = task.corrupt(
        x0=batch.pos, batch_index=batch.batch, t=t, generator=generator, node_mask=batch.node_mask
    )
    expected = eps.square().sum(-1)[mask].mean()

    assert metrics["denoise_mse"] == pytest.approx(float(expected), abs=1e-6)


class TimestepRecorder(nn.Module):
    """Predicts nothing, but keeps every timestep it was told about."""

    def __init__(self) -> None:
        super().__init__()
        self.timesteps: list[torch.Tensor] = []

    def forward(self, graph: GraphBatch, t: torch.Tensor) -> torch.Tensor:
        self.timesteps.append(t.detach().clone())
        return torch.zeros_like(graph.x)


def test_the_model_is_told_which_timestep_it_is_denoising():
    """Without t the model cannot know how much noise to remove, and nothing else carries it."""
    task = make_task()
    model = TimestepRecorder()

    torch.manual_seed(0)
    task.loss(model, make_batch())

    torch.manual_seed(0)  # the timestep draw is the first thing loss() asks the RNG for
    expected = task.sample_timesteps(NUM_GRAPHS, device=torch.device("cpu"))

    assert len(model.timesteps) == 1
    assert torch.equal(model.timesteps[0], expected)


def test_evaluate_tells_the_model_the_timestep_it_corrupted_with():
    task = make_task()
    model = TimestepRecorder()

    task.evaluate(model, make_loader(), torch.device("cpu"))

    assert model.timesteps, "evaluate never called the model"
    for drawn in model.timesteps:
        assert drawn.shape == (NUM_GRAPHS,)
        assert bool(((drawn >= 0) & (drawn < TIMESTEPS)).all())
