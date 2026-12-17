import torch
import pytest

from equimol.diffusion import (
    DiffusionSchedule,
    center_coordinates,
    coordinate_noise_mse,
    cosine_beta_schedule,
    linear_beta_schedule,
    q_sample_coordinates,
    sample_backbone_coordinates,
    sample_coordinate_noise,
)
from equimol.diffusion.losses import backbone_bond_loss
from equimol.diffusion.sampling import _ddim_update, _ddpm_update
from equimol.graphs import GraphBatch
from equimol.structure import Structure, StructureBatch
from equimol.training import to_device

pytestmark = pytest.mark.diffusion


def test_backbone_bond_loss_is_invariant_to_rigid_motion():
    clean = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    predicted = torch.tensor([[1.0, 2.0, 3.0], [1.0, 3.5, 3.0]])
    bonds = torch.tensor([[0, 1], [1, 0]])

    torch.testing.assert_close(backbone_bond_loss(predicted, clean, bonds), torch.tensor(0.0))


def test_backbone_bond_loss_masks_missing_atoms_before_computing_lengths():
    clean = torch.tensor([[0., 0., 0.], [1., 0., 0.], [float("nan"), 0., 0.]])
    predicted = clean.clone()
    predicted[1, 0] = 1.5
    predicted.requires_grad_()
    bonds = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

    loss = backbone_bond_loss(predicted, clean, bonds, torch.tensor([True, True, False]))
    torch.testing.assert_close(loss, torch.tensor(0.125))
    loss.backward()
    expected_grad = torch.tensor([[-0.5, 0., 0.], [0.5, 0., 0.], [0., 0., 0.]])
    torch.testing.assert_close(predicted.grad, expected_grad)


@pytest.mark.parametrize("empty_topology", [True, False])
def test_backbone_bond_loss_empty_selection_has_zero_gradient(empty_topology):
    predicted = torch.full((2, 3), float("nan"), requires_grad=True)
    bonds = torch.empty((2, 0), dtype=torch.long) if empty_topology else torch.tensor([[0, 1], [1, 0]])
    mask = None if empty_topology else torch.tensor([True, False])

    loss = backbone_bond_loss(predicted, torch.zeros_like(predicted), bonds, mask)
    torch.testing.assert_close(loss, torch.tensor(0.0))
    loss.backward()
    torch.testing.assert_close(predicted.grad, torch.zeros_like(predicted))


@pytest.mark.parametrize("timestep", [0, 1])
def test_ddpm_update_matches_forward_posterior(timestep):
    schedule = linear_beta_schedule(2, beta_start=0.2, beta_end=0.4)
    clean = torch.tensor([[0.2, 0.5, -0.3]])
    epsilon = torch.tensor([[0.7, -0.4, 0.1]])
    alpha_bar = schedule.alpha_bars[timestep]
    noisy = alpha_bar.sqrt() * clean + (1 - alpha_bar).sqrt() * epsilon
    reverse_noise = torch.tensor([[0.3, 0.6, -0.2]]) if timestep else None

    expected = clean
    if timestep:
        beta = schedule.betas[timestep]
        alpha = schedule.alphas[timestep]
        previous_alpha_bar = schedule.alpha_bars[timestep - 1]
        variance = beta * (1 - previous_alpha_bar) / (1 - alpha_bar)
        expected = (
            beta * previous_alpha_bar.sqrt() / (1 - alpha_bar) * clean
            + alpha.sqrt() * variance / beta * noisy
            + variance.sqrt() * reverse_noise
        )

    torch.testing.assert_close(
        _ddpm_update(noisy, epsilon, timestep, schedule, reverse_noise), expected
    )


@pytest.mark.parametrize(("timestep", "previous_timestep"), [(0, -1), (1, 0), (4, 2)])
def test_ddim_update_recovers_previous_state_with_exact_noise(timestep, previous_timestep):
    schedule = linear_beta_schedule(5, beta_start=0.2, beta_end=0.4)
    clean = torch.tensor([[0.2, 0.5, -0.3]])
    epsilon = torch.tensor([[0.7, -0.4, 0.1]])
    noisy, _ = q_sample_coordinates(
        clean, torch.tensor(timestep), schedule, noise=epsilon, center=False
    )
    expected = clean
    if previous_timestep >= 0:
        expected, _ = q_sample_coordinates(
            clean, torch.tensor(previous_timestep), schedule, noise=epsilon, center=False
        )

    torch.testing.assert_close(
        _ddim_update(noisy, epsilon, timestep, previous_timestep, schedule), expected
    )


@pytest.mark.parametrize(
    ("sampler", "start_t", "timesteps", "message"),
    [
        ("ddim", 5, None, "within the diffusion schedule"),
        ("ddim", 4, [], "start at start_t"),
        ("ddim", 4, [3, 0], "start at start_t"),
        ("ddim", 4, [4, 1], "end at 0"),
        ("ddim", 4, [4, 2.5, 0], "contain integers"),
        ("ddim", 4, [4, 2, 3, 0], "strictly descending"),
        ("ddim", 4, [4, 2, 2, 0], "strictly descending"),
        ("ddpm", 4, [4, 2, 0], "only supported for DDIM"),
        ("ddpm", 4, [4, 3, 2, 1, 0], "only supported for DDIM"),
    ],
)
def test_backbone_sampler_rejects_invalid_timesteps(sampler, start_t, timesteps, message):
    pos = torch.zeros(4, 3)
    structures = StructureBatch.from_structures([Structure(pos, torch.tensor([7, 6, 6, 8]))])

    def unexpected_call(*args):
        pytest.fail("Invalid timesteps must be rejected before featurizing or denoising")

    with pytest.raises(ValueError, match=message):
        sample_backbone_coordinates(
            unexpected_call, unexpected_call, structures, pos, linear_beta_schedule(5),
            start_t=start_t, sampler=sampler, timesteps=timesteps,
        )


@pytest.mark.parametrize(
    ("sampler", "timesteps", "expected_steps", "uses_rng"),
    [
        ("ddim", [4, 2, 0], [4, 2, 0], False),
        ("ddpm", None, [4, 3, 2, 1, 0], True),
        ("ddpm", None, [0], False),
    ],
)
def test_backbone_sampler_rebuilds_centered_graphs(sampler, timesteps, expected_steps, uses_rng):
    pos = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    pos[-1] = float("nan")
    mask = torch.tensor([True, True, True, False])
    elements = torch.tensor([7, 6, 6, 8])
    structures = StructureBatch.from_structures([
        Structure(pos, elements, node_mask=mask),
        Structure(pos + 10, elements, node_mask=mask),
    ])
    states = []
    steps = []

    def assert_centered(values):
        reshaped = values.reshape(2, 4, 3)
        torch.testing.assert_close(reshaped[:, mask].mean(dim=1), torch.zeros(2, 3), atol=1e-6, rtol=0)
        torch.testing.assert_close(reshaped[:, ~mask], torch.zeros(2, 1, 3))

    def featurize(batch):
        assert_centered(batch.pos)
        states.append(batch.pos.clone())
        return GraphBatch(
            h=batch.pos.new_zeros((8, 1)), x=batch.pos, edge_index=torch.empty((2, 0), dtype=torch.long),
            batch=batch.batch, num_graphs=batch.num_structures, node_mask=batch.node_mask,
        )

    def predict(graph, model_t):
        assert model_t.shape == (2,) and model_t.dtype == torch.long
        assert torch.equal(model_t, model_t[:1].expand_as(model_t))
        steps.append(model_t[0].item())
        return torch.zeros_like(graph.x)

    generator = torch.Generator().manual_seed(3)
    rng_before = generator.get_state()
    result = sample_backbone_coordinates(
        predict, featurize, structures, structures.pos, linear_beta_schedule(5),
        start_t=expected_steps[0], sampler=sampler, timesteps=timesteps, generator=generator,
    )

    assert steps == expected_steps
    assert len(states) == len(expected_steps)
    if len(states) > 1:
        assert not torch.equal(states[0], states[1])
    assert torch.equal(rng_before, generator.get_state()) is (not uses_rng)
    assert_centered(result)


def _oracle_batch(dtype=torch.float64):
    """Two chains, the second missing a backbone oxygen, with NaN in the absent slot."""
    pos = torch.arange(12, dtype=dtype).reshape(4, 3)
    elements = torch.tensor([7, 6, 6, 8])
    absent = torch.ones(4, dtype=torch.bool)
    absent[3] = False
    holed = pos.clone()
    holed[3] = float("nan")
    return StructureBatch.from_structures([
        Structure(pos, elements, node_mask=torch.ones(4, dtype=torch.bool)),
        Structure(holed + 10, elements, node_mask=absent),
    ])


def _oracle_featurize(batch):
    return GraphBatch(
        h=batch.pos.new_zeros((batch.pos.shape[0], 1)), x=batch.pos,
        edge_index=torch.empty((2, 0), dtype=torch.long), batch=batch.batch,
        num_graphs=batch.num_structures, node_mask=batch.node_mask,
    )


def _centered(values, structures):
    """x0 as the sampler returns it: per-structure mean over present atoms removed, slots zeroed."""
    mask = structures.node_mask[:, None]
    present = torch.where(mask, values, torch.zeros_like(values))
    sums = torch.zeros(structures.num_structures, 3, dtype=values.dtype).index_add_(0, structures.batch, present)
    counts = torch.zeros(structures.num_structures, 1, dtype=values.dtype).index_add_(
        0, structures.batch, mask.to(values.dtype)
    )
    return torch.where(mask, present - (sums / counts)[structures.batch], torch.zeros_like(values))


@pytest.mark.parametrize("timesteps", [None, [40, 27, 9, 0], [40, 0]])
def test_backbone_sampler_recovers_x0_from_exact_noise(timesteps):
    """A denoiser returning the true epsilon must invert the forward process, on any DDIM grid.

    The step algebra is checked per update elsewhere; this pins the loop that composes them,
    where a wrong prev_t or a dropped final step would otherwise pass unnoticed.
    """
    schedule = cosine_beta_schedule(50, dtype=torch.float64)
    structures = _oracle_batch()
    x0 = _centered(structures.pos.nan_to_num(), structures)
    epsilon = _centered(torch.randn(8, 3, generator=torch.Generator().manual_seed(5), dtype=torch.float64), structures)
    start_t = 40
    x_start, _ = q_sample_coordinates(
        x0, torch.tensor(start_t), schedule, batch=structures.batch, noise=epsilon, center=False
    )

    recovered = sample_backbone_coordinates(
        lambda graph, model_t: epsilon, _oracle_featurize, structures, x_start, schedule,
        start_t=start_t, sampler="ddim", timesteps=timesteps,
    )

    torch.testing.assert_close(recovered, x0, atol=1e-10, rtol=0)
    assert not recovered.isnan().any()
    assert bool((recovered[~structures.node_mask] == 0).all())


def test_backbone_sampler_is_rotation_equivariant():
    """Rotating the state and the predicted noise rotates the samples: epsilon lives in coordinates."""
    schedule = cosine_beta_schedule(50, dtype=torch.float64)
    structures = _oracle_batch()
    x_start = _centered(torch.randn(8, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64), structures)
    epsilon = _centered(torch.randn(8, 3, generator=torch.Generator().manual_seed(2), dtype=torch.float64), structures)
    angle = torch.tensor(0.7, dtype=torch.float64)
    rotation = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, torch.cos(angle), -torch.sin(angle)],
        [0.0, torch.sin(angle), torch.cos(angle)],
    ], dtype=torch.float64)

    def sample(structures, state, noise):
        return sample_backbone_coordinates(
            lambda graph, model_t: noise, _oracle_featurize, structures, state, schedule,
            start_t=20, sampler="ddim",
        )

    plain = sample(structures, x_start, epsilon)
    turned = sample(structures.with_pos(structures.pos @ rotation.T), x_start @ rotation.T, epsilon @ rotation.T)

    torch.testing.assert_close(turned, plain @ rotation.T, atol=1e-12, rtol=0)


def _ddpm_sample(structures, x_start, schedule, seed, device="cpu"):
    return sample_backbone_coordinates(
        lambda graph, model_t: torch.zeros_like(graph.x), _oracle_featurize, structures,
        x_start, schedule, start_t=5, sampler="ddpm",
        generator=torch.Generator(device=device).manual_seed(seed),
    )


def test_backbone_sampler_ddpm_is_reproducible_from_a_seed():
    """One seed, one ensemble: the only entropy a DDPM run adds is the generator's."""
    schedule = cosine_beta_schedule(10, dtype=torch.float32)
    structures = _oracle_batch(dtype=torch.float32)
    x_start = _centered(torch.zeros(8, 3), structures)

    repeated = (_ddpm_sample(structures, x_start, schedule, 11) for _ in range(2))
    torch.testing.assert_close(*repeated)
    assert not torch.equal(
        _ddpm_sample(structures, x_start, schedule, 11),
        _ddpm_sample(structures, x_start, schedule, 12),
    )


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    reason="needs an accelerator to put the generator on a different device from the model",
)
def test_backbone_sampler_accepts_a_cpu_generator_on_an_accelerator():
    """torch.randn wants the generator's own device, and the obvious caller seeds one on the CPU.

    Skipped on a CPU-only runner, where the two devices coincide and nothing is exercised.
    """
    device = "cuda" if torch.cuda.is_available() else "mps"
    schedule = cosine_beta_schedule(10, dtype=torch.float32)
    structures = to_device(_oracle_batch(dtype=torch.float32), device)
    x_start = _centered(torch.zeros(8, 3), _oracle_batch(dtype=torch.float32)).to(device)

    moved = _ddpm_sample(structures, x_start, schedule, 11)
    assert moved.device.type == device
    # The same CPU seed reproduces the run wherever the model ran.
    on_cpu = _ddpm_sample(
        _oracle_batch(dtype=torch.float32),
        _centered(torch.zeros(8, 3), _oracle_batch(dtype=torch.float32)),
        schedule, 11,
    )
    torch.testing.assert_close(moved.cpu(), on_cpu, atol=1e-6, rtol=0)


def test_linear_beta_schedule_returns_expected_shapes_and_values():
    schedule = linear_beta_schedule(
        4,
        beta_start=0.1,
        beta_end=0.4,
    )

    expected_betas = torch.tensor([0.1, 0.2, 0.3, 0.4])
    expected_alphas = 1.0 - expected_betas

    assert isinstance(schedule, DiffusionSchedule)
    assert torch.allclose(schedule.betas, expected_betas)
    assert torch.allclose(schedule.alphas, expected_alphas)
    assert torch.allclose(schedule.alpha_bars, torch.cumprod(expected_alphas, dim=0))


def test_linear_beta_schedule_preserves_device_and_dtype():
    schedule = linear_beta_schedule(
        3,
        dtype=torch.float64,
    )

    assert schedule.betas.dtype == torch.float64
    assert schedule.alphas.dtype == torch.float64
    assert schedule.alpha_bars.dtype == torch.float64


def test_linear_beta_schedule_alpha_bars_are_monotonic_decreasing():
    schedule = linear_beta_schedule(100)

    assert torch.all(schedule.alpha_bars[1:] <= schedule.alpha_bars[:-1])
    assert torch.all(schedule.alpha_bars > 0)
    assert torch.all(schedule.alpha_bars <= 1)


def test_linear_beta_schedule_validates_inputs():
    with pytest.raises(ValueError, match="num_timesteps"):
        linear_beta_schedule(0)

    with pytest.raises(ValueError, match="beta_start"):
        linear_beta_schedule(10, beta_start=0.0)

    with pytest.raises(ValueError, match="beta_end"):
        linear_beta_schedule(10, beta_end=0.0)

    with pytest.raises(ValueError, match="less than 1"):
        linear_beta_schedule(10, beta_start=1.0)

    with pytest.raises(ValueError, match="<="):
        linear_beta_schedule(10, beta_start=0.2, beta_end=0.1)

    with pytest.raises(TypeError, match="floating point"):
        linear_beta_schedule(10, dtype=torch.long)


def test_cosine_beta_schedule_returns_expected_shapes():
    schedule = cosine_beta_schedule(8)

    assert isinstance(schedule, DiffusionSchedule)
    assert schedule.betas.shape == (8,)
    assert schedule.alphas.shape == (8,)
    assert schedule.alpha_bars.shape == (8,)


def test_cosine_beta_schedule_preserves_device_and_dtype():
    schedule = cosine_beta_schedule(
        8,
        dtype=torch.float64,
    )

    assert schedule.betas.dtype == torch.float64
    assert schedule.alphas.dtype == torch.float64
    assert schedule.alpha_bars.dtype == torch.float64


def test_cosine_beta_schedule_has_valid_monotonic_values():
    schedule = cosine_beta_schedule(100)

    assert torch.all(schedule.betas >= 0)
    assert torch.all(schedule.betas < 1)
    assert torch.all(schedule.alphas > 0)
    assert torch.all(schedule.alphas <= 1)
    assert torch.all(schedule.alpha_bars[1:] <= schedule.alpha_bars[:-1])
    assert torch.all(schedule.alpha_bars > 0)
    assert torch.all(schedule.alpha_bars <= 1)


def test_cosine_beta_schedule_clamps_max_beta():
    schedule = cosine_beta_schedule(10, max_beta=0.5)

    assert torch.all(schedule.betas <= 0.5)
    assert torch.isclose(schedule.betas[-1], torch.tensor(0.5))


def test_cosine_beta_schedule_alpha_bars_match_clamped_betas():
    schedule = cosine_beta_schedule(20, max_beta=0.5)

    assert torch.allclose(schedule.alpha_bars, torch.cumprod(schedule.alphas, dim=0))


def test_cosine_beta_schedule_validates_inputs():
    with pytest.raises(ValueError, match="num_timesteps"):
        cosine_beta_schedule(0)

    with pytest.raises(ValueError, match="s"):
        cosine_beta_schedule(10, s=0.0)

    with pytest.raises(ValueError, match="max_beta"):
        cosine_beta_schedule(10, max_beta=0.0)

    with pytest.raises(ValueError, match="less than 1"):
        cosine_beta_schedule(10, max_beta=1.0)

    with pytest.raises(TypeError, match="floating point"):
        cosine_beta_schedule(10, dtype=torch.long)


def test_center_coordinates_centers_single_graph():
    x = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [3.0, 4.0, 5.0],
            [5.0, 6.0, 7.0],
        ]
    )

    centered = center_coordinates(x)

    assert centered.shape == x.shape
    assert torch.allclose(centered.mean(dim=0), torch.zeros(3))


def test_center_coordinates_centers_each_graph_with_non_contiguous_batch_ids():
    x = torch.tensor(
        [
            [1.0, 0.0],
            [3.0, 2.0],
            [10.0, 4.0],
            [14.0, 8.0],
        ]
    )
    batch = torch.tensor([0, 0, 2, 2])

    centered = center_coordinates(x, batch=batch)

    assert torch.allclose(centered[batch == 0].mean(dim=0), torch.zeros(2))
    assert torch.allclose(centered[batch == 2].mean(dim=0), torch.zeros(2))


def test_center_coordinates_validates_inputs():
    x = torch.randn(4, 3)

    with pytest.raises(ValueError, match="shape"):
        center_coordinates(torch.randn(4, 3, 1))

    with pytest.raises(ValueError, match="length"):
        center_coordinates(x, batch=torch.tensor([0, 0]))

    with pytest.raises(TypeError, match="torch.long"):
        center_coordinates(x, batch=torch.tensor([0.0, 0.0, 1.0, 1.0]))

    with pytest.raises(ValueError, match="non-negative"):
        center_coordinates(x, batch=torch.tensor([0, 0, 1, -1]))


def test_sample_coordinate_noise_matches_input_shape_dtype_and_device():
    x = torch.randn(6, 3, dtype=torch.float64)

    noise = sample_coordinate_noise(x, center=False)

    assert noise.shape == x.shape
    assert noise.dtype == x.dtype
    assert noise.device == x.device


def test_sample_coordinate_noise_can_center_per_graph():
    x = torch.randn(5, 3)
    batch = torch.tensor([0, 0, 1, 1, 1])

    noise = sample_coordinate_noise(x, batch=batch, center=True)

    assert torch.allclose(noise[batch == 0].mean(dim=0), torch.zeros(3), atol=1e-6)
    assert torch.allclose(noise[batch == 1].mean(dim=0), torch.zeros(3), atol=1e-6)


def test_q_sample_coordinates_applies_forward_equation_for_scalar_timestep():
    schedule = DiffusionSchedule(
        betas=torch.tensor([0.0, 0.75]),
        alphas=torch.tensor([1.0, 0.25]),
        alpha_bars=torch.tensor([1.0, 0.25]),
    )
    x0 = torch.tensor([[2.0, 0.0], [0.0, 4.0]])
    noise = torch.tensor([[1.0, 1.0], [2.0, 2.0]])

    x_t, target_noise = q_sample_coordinates(
        x0,
        torch.tensor(1),
        schedule,
        noise=noise,
        center=False,
    )

    expected = 0.5 * x0 + torch.sqrt(torch.tensor(0.75)) * noise
    assert torch.allclose(x_t, expected)
    assert torch.equal(target_noise, noise)


def test_q_sample_coordinates_uses_graph_wise_timesteps():
    schedule = DiffusionSchedule(
        betas=torch.tensor([0.0, 0.75]),
        alphas=torch.tensor([1.0, 0.25]),
        alpha_bars=torch.tensor([1.0, 0.25]),
    )
    x0 = torch.tensor([[2.0, 0.0], [0.0, 4.0], [6.0, 8.0]])
    noise = torch.ones_like(x0)
    batch = torch.tensor([0, 0, 1])
    t = torch.tensor([0, 1])

    x_t, _ = q_sample_coordinates(
        x0,
        t,
        schedule,
        batch=batch,
        noise=noise,
        center=False,
    )

    expected_graph_0 = x0[:2]
    expected_graph_1 = 0.5 * x0[2:] + torch.sqrt(torch.tensor(0.75)) * noise[2:]

    assert torch.allclose(x_t[:2], expected_graph_0)
    assert torch.allclose(x_t[2:], expected_graph_1)


def test_q_sample_coordinates_centers_outputs_when_requested():
    schedule = DiffusionSchedule(
        betas=torch.tensor([0.5]),
        alphas=torch.tensor([0.5]),
        alpha_bars=torch.tensor([0.5]),
    )
    x0 = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [3.0, 4.0, 5.0],
            [10.0, 0.0, 0.0],
            [14.0, 2.0, 4.0],
        ]
    )
    noise = torch.ones_like(x0)
    batch = torch.tensor([0, 0, 1, 1])

    x_t, target_noise = q_sample_coordinates(
        x0,
        torch.tensor([0, 0]),
        schedule,
        batch=batch,
        noise=noise,
        center=True,
    )

    assert torch.allclose(x_t[batch == 0].mean(dim=0), torch.zeros(3))
    assert torch.allclose(x_t[batch == 1].mean(dim=0), torch.zeros(3))
    assert torch.allclose(target_noise, torch.zeros_like(noise))


def test_q_sample_coordinates_validates_inputs():
    schedule = linear_beta_schedule(3)
    x0 = torch.randn(4, 3)

    with pytest.raises(ValueError, match="x0"):
        q_sample_coordinates(torch.randn(4, 3, 1), torch.tensor(0), schedule)

    with pytest.raises(ValueError, match="noise"):
        q_sample_coordinates(x0, torch.tensor(0), schedule, noise=torch.randn(4, 2))

    with pytest.raises(ValueError, match="batch"):
        q_sample_coordinates(x0, torch.tensor([0, 1]), schedule)

    with pytest.raises(ValueError, match="cover all batch"):
        q_sample_coordinates(
            x0,
            torch.tensor([0, 1]),
            schedule,
            batch=torch.tensor([0, 0, 2, 2]),
        )

    with pytest.raises(ValueError, match="outside"):
        q_sample_coordinates(x0, torch.tensor(3), schedule)


def test_coordinate_noise_mse_returns_unmasked_node_mean():
    eps_hat = torch.tensor([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0]])
    eps = torch.tensor([[0.0, 2.0, 1.0], [1.0, 0.0, 2.0]])

    loss = coordinate_noise_mse(eps_hat, eps)

    expected_per_node = torch.tensor([5.0, 5.0])
    assert torch.allclose(loss, expected_per_node.mean())


def test_coordinate_noise_mse_supports_node_mask():
    eps_hat = torch.tensor([[1.0, 2.0], [4.0, 4.0], [2.0, 0.0]])
    eps = torch.tensor([[0.0, 2.0], [0.0, 0.0], [1.0, 1.0]])
    mask = torch.tensor([1.0, 0.0, 1.0])

    loss = coordinate_noise_mse(eps_hat, eps, node_mask=mask)

    expected = torch.tensor((1.0 + 2.0) / 2.0)
    assert torch.allclose(loss, expected)


def test_coordinate_noise_mse_supports_column_node_mask():
    eps_hat = torch.tensor([[1.0, 1.0], [4.0, 4.0]])
    eps = torch.zeros_like(eps_hat)
    mask = torch.tensor([[1.0], [0.0]])

    loss = coordinate_noise_mse(eps_hat, eps, node_mask=mask)

    assert torch.allclose(loss, torch.tensor(2.0))


def test_coordinate_noise_mse_preserves_gradients():
    eps_hat = torch.tensor([[1.0, 2.0]], requires_grad=True)
    eps = torch.zeros_like(eps_hat)

    loss = coordinate_noise_mse(eps_hat, eps)
    loss.backward()

    assert eps_hat.grad is not None
    assert torch.allclose(eps_hat.grad, torch.tensor([[2.0, 4.0]]))


def test_coordinate_noise_mse_validates_inputs():
    eps_hat = torch.randn(3, 2)
    eps = torch.randn(3, 2)

    with pytest.raises(ValueError, match="eps_hat"):
        coordinate_noise_mse(torch.randn(3, 2, 1), eps)

    with pytest.raises(ValueError, match="eps"):
        coordinate_noise_mse(eps_hat, torch.randn(3, 3))

    with pytest.raises(ValueError, match="node_mask"):
        coordinate_noise_mse(eps_hat, eps, node_mask=torch.ones(2))

    with pytest.raises(ValueError, match="valid node"):
        coordinate_noise_mse(eps_hat, eps, node_mask=torch.zeros(3))

    with pytest.raises(TypeError, match="floating point"):
        coordinate_noise_mse(eps_hat.long(), eps)
