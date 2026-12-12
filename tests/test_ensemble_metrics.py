"""Tests for equimol.metrics.ensemble.

Contract:
    pairwise_rmsd(ensemble [M, N, 3]) -> scalar, mean aligned RMSD over pairs i < j
    rmsf(ensemble, reference=None) -> [N], after superimposing onto reference (default: first frame)
    rmsf_correlation(ensemble, reference_ensemble) -> scalar Pearson r, nan for a constant profile
All metrics are invariant to rotating or translating any frame.
"""

import itertools
import math

import pytest
import torch

from equimol.geometry.alignment import rmsd
from equimol.metrics import pairwise_rmsd, rmsf, rmsf_correlation

pytestmark = pytest.mark.metrics

DTYPE = torch.float64
N = 30
AMPLITUDE = torch.linspace(0.1, 2.0, N, dtype=DTYPE)  # per-residue motion, Å


def _rotation(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=DTYPE))
    q[:, 0] *= torch.sign(torch.linalg.det(q))
    return q


def _base(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return 3.0 * torch.randn(N, 3, generator=g, dtype=DTYPE)


def _ensemble(m: int = 40, seed: int = 0, amplitude: torch.Tensor = AMPLITUDE, tumble: bool = True) -> torch.Tensor:
    """Frames of one structure with known per-residue noise, each randomly rotated and shifted."""
    g = torch.Generator().manual_seed(seed + 1000)
    frames = _base() + amplitude[:, None] * torch.randn(m, N, 3, generator=g, dtype=DTYPE)
    if tumble:
        frames = torch.stack([f @ _rotation(seed * 1000 + k).mT + k for k, f in enumerate(frames)])
    return frames


def _move_one_frame(ensemble: torch.Tensor, k: int = 3) -> torch.Tensor:
    moved = ensemble.clone()
    moved[k] = moved[k] @ _rotation(999).mT - 7.0
    return moved


def _rigid(m: int = 5) -> torch.Tensor:
    return torch.stack([_base() @ _rotation(s).mT + s for s in range(m)])


# --- validation ---------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", [pairwise_rmsd, rmsf])
@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(N, 3),  # one frame without the frame axis
        torch.zeros(4, N, 2),  # not xyz
        torch.zeros(1, N, 3),  # a single frame
        torch.zeros(4, N, 3, dtype=torch.long),  # not float
    ],
    ids=["2d", "last-dim-2", "one-frame", "integer"],
)
def test_metrics_reject_bad_ensembles(metric, bad):
    with pytest.raises(ValueError):
        metric(bad)


# --- pairwise_rmsd ------------------------------------------------------------------------------


def test_pairwise_rmsd_is_scalar():
    assert pairwise_rmsd(_ensemble(6)).shape == ()


def test_pairwise_rmsd_matches_loop_over_pairs():
    ens = _ensemble(7)
    expected = torch.stack([rmsd(ens[i], ens[j]) for i, j in itertools.combinations(range(7), 2)]).mean()
    torch.testing.assert_close(pairwise_rmsd(ens), expected)


def test_pairwise_rmsd_two_frames_is_their_rmsd():
    ens = _ensemble(2)
    torch.testing.assert_close(pairwise_rmsd(ens), rmsd(ens[0], ens[1]))


def test_pairwise_rmsd_zero_for_rigid_copies():
    torch.testing.assert_close(pairwise_rmsd(_rigid()), torch.tensor(0.0, dtype=DTYPE))


def test_pairwise_rmsd_invariant_to_moving_one_frame():
    ens = _ensemble(6)
    torch.testing.assert_close(pairwise_rmsd(_move_one_frame(ens)), pairwise_rmsd(ens))


def test_pairwise_rmsd_grows_with_spread():
    assert pairwise_rmsd(_ensemble(10, amplitude=2 * AMPLITUDE)) > pairwise_rmsd(_ensemble(10))


# --- rmsf ---------------------------------------------------------------------------------------


def test_rmsf_shape():
    assert rmsf(_ensemble(5)).shape == (N,)


def test_rmsf_zero_for_rigid_copies():
    torch.testing.assert_close(rmsf(_rigid()), torch.zeros(N, dtype=DTYPE))


def test_rmsf_tracks_known_per_residue_motion():
    profile = rmsf(_ensemble(200))
    r = torch.corrcoef(torch.stack([profile, AMPLITUDE]))[0, 1]
    assert r > 0.95


def test_rmsf_invariant_to_moving_one_frame():
    ens = _ensemble(10)
    torch.testing.assert_close(rmsf(_move_one_frame(ens, k=4)), rmsf(ens))


def test_rmsf_uses_first_frame_by_default():
    ens = _ensemble(10)
    torch.testing.assert_close(rmsf(ens), rmsf(ens, reference=ens[0]))


def test_rmsf_reference_changes_result_slightly():
    ens = _ensemble(10)
    a, b = rmsf(ens, reference=ens[0]), rmsf(ens, reference=ens[5])
    assert not torch.allclose(a, b)
    torch.testing.assert_close(a, b, atol=0.5, rtol=0)


def test_rmsf_matches_biotite():
    struc = pytest.importorskip("biotite.structure")
    ens = _ensemble(20)
    stack = struc.AtomArrayStack(20, N)
    stack.coord = ens.numpy()
    result = struc.superimpose(stack[0], stack)
    fitted = result[0] if isinstance(result, tuple) else result.apply(stack)  # biotite 1.x vs 2.x
    expected = struc.rmsf(struc.average(fitted), fitted)
    torch.testing.assert_close(rmsf(ens), torch.as_tensor(expected, dtype=DTYPE), atol=1e-4, rtol=0)


# --- rmsf_correlation ---------------------------------------------------------------------------


def test_rmsf_correlation_of_ensemble_with_itself_is_one():
    ens = _ensemble(10)
    torch.testing.assert_close(rmsf_correlation(ens, ens), torch.tensor(1.0, dtype=DTYPE))


def test_rmsf_correlation_matches_pearson():
    a, b = _ensemble(30, seed=1), _ensemble(50, seed=2, amplitude=AMPLITUDE.flip(0) + AMPLITUDE)
    expected = torch.corrcoef(torch.stack([rmsf(a), rmsf(b)]))[0, 1]
    torch.testing.assert_close(rmsf_correlation(a, b), expected)


def test_rmsf_correlation_is_symmetric():
    a, b = _ensemble(30, seed=1), _ensemble(20, seed=2)
    torch.testing.assert_close(rmsf_correlation(a, b), rmsf_correlation(b, a))


def test_rmsf_correlation_high_for_same_motion_low_for_reversed():
    a, b = _ensemble(100, seed=1), _ensemble(100, seed=2)
    reversed_motion = _ensemble(100, seed=3, amplitude=AMPLITUDE.flip(0))
    assert rmsf_correlation(a, b) > 0.9
    assert rmsf_correlation(a, reversed_motion) < -0.5


def test_rmsf_correlation_ignores_overall_scale():
    a = _ensemble(100, seed=1)
    big = _ensemble(100, seed=2, amplitude=3 * AMPLITUDE)
    assert rmsf_correlation(a, big) > 0.9


def test_rmsf_correlation_nan_for_constant_profile():
    assert math.isnan(rmsf_correlation(_rigid(), _ensemble(10)).item())
    assert math.isnan(rmsf_correlation(_ensemble(10), _rigid()).item())


@pytest.mark.parametrize(
    ("ensemble", "reference"),
    [
        (torch.zeros(5, N - 1, 3), torch.zeros(5, N, 3)),  # residue mismatch
        (torch.zeros(N, 3), torch.zeros(5, N, 3)),  # missing frame axis
        (torch.zeros(5, N, 3), torch.zeros(1, N, 3)),  # one reference frame
    ],
)
def test_rmsf_correlation_rejects_bad_inputs(ensemble, reference):
    with pytest.raises(ValueError):
        rmsf_correlation(ensemble, reference)
