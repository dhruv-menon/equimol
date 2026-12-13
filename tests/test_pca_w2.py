"""Tests for the PCA subspace metrics in equimol.metrics.ensemble.

Contract:
    pca_projection(ensemble, basis_ensemble, num_components) -> [M, num_components]
        both flattened to [frames, 3N] and centred on the BASIS mean
    pca_w2(ensemble, reference, fit, num_components) -> scalar Å
        fit="reference": PCA on the reference alone (AlphaFlow's MD PCA W2)
        fit="joint":     PCA on an equal-weight pool of both (Joint PCA W2)

Ensembles here are synthetic: a fixed structure plus motion along chosen, orthogonal
directions, so the right answer is known by construction.
"""

import math

import pytest
import torch

from equimol.metrics import pca_projection, pca_w2

pytestmark = pytest.mark.metrics

DTYPE = torch.float64
N = 20


def _base() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return 5.0 * torch.randn(N, 3, generator=g, dtype=DTYPE)


def _direction(residue: int, axis: int) -> torch.Tensor:
    """A unit displacement of one residue along one axis: an orthogonal 'mode'."""
    d = torch.zeros(N, 3, dtype=DTYPE)
    d[residue, axis] = 1.0
    return d


HINGE = _direction(0, 0)
LOOP = _direction(5, 1)


def _ensemble(m: int, hinge: float = 0.0, loop: float = 0.0, jitter: float = 0.02, seed: int = 0) -> torch.Tensor:
    """m frames of one structure moving by `hinge` along HINGE and `loop` along LOOP."""
    g = torch.Generator().manual_seed(seed)
    amp = lambda scale: scale * torch.randn(m, 1, 1, generator=g, dtype=DTYPE)
    return _base() + jitter * torch.randn(m, N, 3, generator=g, dtype=DTYPE) + amp(hinge) * HINGE + amp(loop) * LOOP


def _rigid(m: int = 50) -> torch.Tensor:
    return _base().expand(m, N, 3).clone()


# --- pca_projection -----------------------------------------------------------------------------


def test_projection_shape():
    assert pca_projection(_ensemble(30, hinge=2.0), _ensemble(100, hinge=2.0, seed=1), 3).shape == (30, 3)


def test_projection_of_the_basis_is_centred():
    basis = _ensemble(100, hinge=2.0)
    torch.testing.assert_close(pca_projection(basis, basis).mean(dim=0), torch.zeros(2, dtype=DTYPE))


def test_projection_recovers_the_moving_mode():
    # One mode of motion: PC1 carries essentially all the variance.
    basis = _ensemble(200, hinge=3.0, jitter=0.01)
    spread = pca_projection(basis, basis).std(dim=0)
    assert spread[0] > 20 * spread[1]


def test_projection_components_are_ordered_by_variance():
    basis = _ensemble(300, hinge=3.0, loop=1.0, jitter=0.01)
    spread = pca_projection(basis, basis, num_components=3).std(dim=0)
    assert spread[0] > spread[1] > spread[2]


def test_projection_uses_the_basis_mean_not_its_own():
    basis = _ensemble(100, hinge=2.0)
    shifted = _ensemble(40, hinge=2.0, seed=2) + 10.0 * HINGE
    # A displaced ensemble must not come out centred: the offset is real information.
    assert pca_projection(shifted, basis).mean(dim=0).abs().max() > 1.0


def test_projection_is_row_wise():
    basis = _ensemble(100, hinge=2.0)
    ensemble = _ensemble(40, hinge=2.0, seed=2)
    whole = pca_projection(ensemble, basis)
    torch.testing.assert_close(pca_projection(ensemble[7:8], basis), whole[7:8])


def test_projection_is_order_independent():
    basis = _ensemble(100, hinge=2.0)
    ensemble = _ensemble(40, hinge=2.0, seed=2)
    perm = torch.randperm(40, generator=torch.Generator().manual_seed(3))
    torch.testing.assert_close(pca_projection(ensemble[perm], basis), pca_projection(ensemble, basis)[perm])


def test_projection_preserves_dtype():
    basis, ensemble = _ensemble(60, hinge=2.0).float(), _ensemble(10, hinge=2.0, seed=1).float()
    assert pca_projection(ensemble, basis).dtype == torch.float32


@pytest.mark.parametrize(
    ("ensemble", "basis", "num_components", "match"),
    [
        (_ensemble(10, hinge=1.0)[:, :5], _ensemble(40, hinge=1.0), 2, "same residues"),
        (_ensemble(10, hinge=1.0), _ensemble(40, hinge=1.0), 0, "num_components"),
        (_ensemble(10, hinge=1.0), _ensemble(40, hinge=1.0), 999, "num_components"),
    ],
)
def test_projection_rejects_bad_inputs(ensemble, basis, num_components, match):
    with pytest.raises(ValueError, match=match):
        pca_projection(ensemble, basis, num_components)


# --- pca_w2: basic properties -------------------------------------------------------------------


@pytest.mark.parametrize("fit", ["reference", "joint"])
def test_w2_of_an_ensemble_with_itself_is_zero(fit):
    reference = _ensemble(200, hinge=3.0)
    torch.testing.assert_close(pca_w2(reference, reference, fit), torch.zeros((), dtype=DTYPE))


@pytest.mark.parametrize("fit", ["reference", "joint"])
def test_w2_is_a_non_negative_scalar(fit):
    value = pca_w2(_ensemble(50, hinge=1.0, seed=1), _ensemble(200, hinge=3.0), fit)
    assert value.shape == () and value >= 0


def test_w2_joint_is_symmetric():
    a, b = _ensemble(80, hinge=3.0, seed=1), _ensemble(200, hinge=3.0, loop=1.0)
    torch.testing.assert_close(pca_w2(a, b, "joint"), pca_w2(b, a, "joint"))


def test_w2_reference_is_not_symmetric():
    a, b = _ensemble(80, hinge=1.0, seed=1), _ensemble(200, hinge=3.0, loop=2.0)
    assert not torch.isclose(pca_w2(a, b, "reference"), pca_w2(b, a, "reference"))


@pytest.mark.parametrize("fit", ["reference", "joint"])
def test_w2_preserves_dtype(fit):
    value = pca_w2(_ensemble(50, hinge=1.0, seed=1).float(), _ensemble(200, hinge=3.0).float(), fit)
    assert value.dtype == torch.float32


def test_w2_is_differentiable():
    ensemble = _ensemble(60, hinge=2.0, seed=1).requires_grad_()
    pca_w2(ensemble, _ensemble(200, hinge=3.0), "joint").backward()
    assert ensemble.grad is not None and torch.isfinite(ensemble.grad).all()


# --- pca_w2: does it measure the right thing? -----------------------------------------------------


MD = _ensemble(400, hinge=3.0, seed=1)

# pca_w2 reports Å / sqrt(N), so thresholds are written relative to the spread of the reference
# itself: SPREAD is roughly what a completely wrong answer costs on this fixture.
SPREAD = (pca_w2(_rigid(250), MD, "reference") / 3.0).item()


@pytest.mark.parametrize("fit", ["reference", "joint"])
def test_w2_small_for_a_matching_ensemble(fit):
    assert pca_w2(_ensemble(250, hinge=3.0, seed=2), MD, fit) < 0.5


@pytest.mark.parametrize("fit", ["reference", "joint"])
def test_w2_large_for_a_collapsed_ensemble(fit):
    # A single rigid structure has no spread at all, so it must cost far more than the noise floor.
    assert pca_w2(_rigid(250), MD, fit) > 2.0 * SPREAD


@pytest.mark.parametrize("fit", ["reference", "joint"])
def test_w2_penalises_the_wrong_direction(fit):
    matching = pca_w2(_ensemble(250, hinge=3.0, seed=2), MD, fit)
    wrong = pca_w2(_ensemble(250, loop=3.0, seed=3), MD, fit)
    assert wrong > 5 * matching


@pytest.mark.parametrize("fit", ["reference", "joint"])
def test_w2_grows_with_the_amplitude_error(fit):
    errors = [pca_w2(_ensemble(250, hinge=h, seed=2), MD, fit) for h in (3.0, 4.5, 6.0)]
    assert errors[0] < errors[1] < errors[2]


def test_joint_fit_catches_spurious_motion_that_reference_fit_misses():
    # The discriminating case: MD's motion reproduced correctly PLUS motion MD never makes.
    extra = _ensemble(250, hinge=3.0, loop=3.0, seed=3)
    assert pca_w2(extra, MD, "joint") > 3 * pca_w2(extra, MD, "reference")


def test_reference_fit_ignores_motion_outside_the_md_subspace():
    # Same hinge motion, differing only in a direction MD does not explore.
    plain = _ensemble(250, hinge=3.0, seed=2)
    with_loop = _ensemble(250, hinge=3.0, loop=3.0, seed=2)
    assert pca_w2(with_loop, MD, "reference") - pca_w2(plain, MD, "reference") < 1.0


def test_w2_detects_a_shifted_mean():
    # Right spread, wrong average structure: the mean term must catch it.
    shifted = _ensemble(250, hinge=3.0, seed=2) + 5.0 * HINGE
    assert pca_w2(shifted, MD, "reference") > 2.0 * SPREAD


# --- pca_w2: the joint basis ----------------------------------------------------------------------


def test_joint_basis_weights_both_ensembles_equally():
    # With far more reference frames than predicted ones, a naive pooled basis would be the
    # reference basis, making joint collapse onto reference. Equal weighting must not.
    reference = _ensemble(1000, hinge=3.0, seed=1)
    prediction = _ensemble(50, loop=3.0, seed=4)  # moves only where the reference does not
    assert pca_w2(prediction, reference, "joint") > pca_w2(prediction, reference, "reference")


def test_joint_scaling_matches_averaging_the_covariances():
    # The 1/sqrt(frames) scaling should give the eigenvectors of (Cov_a + Cov_b), which is what
    # "equal weight" means. Check the subspace agrees with an explicit covariance average.
    a = _ensemble(600, hinge=3.0, seed=1).reshape(600, -1)
    b = _ensemble(60, loop=3.0, seed=4).reshape(60, -1)
    ac, bc = a - a.mean(0), b - b.mean(0)
    _, _, vh = torch.linalg.svd(torch.cat([ac / math.sqrt(len(ac)), bc / math.sqrt(len(bc))]), full_matrices=False)
    covariance = ac.mT @ ac / len(ac) + bc.mT @ bc / len(bc)
    eigenvectors = torch.linalg.eigh(covariance).eigenvectors
    for k in range(2):  # sign of a component is arbitrary
        overlap = (vh[k] @ eigenvectors[:, -1 - k]).abs()
        torch.testing.assert_close(overlap, torch.ones((), dtype=DTYPE))


# --- validation -------------------------------------------------------------------------------


@pytest.mark.parametrize("fit", ["md", "MD", "", "Reference"])
def test_w2_rejects_an_unknown_fit(fit):
    with pytest.raises(ValueError, match="fit must be"):
        pca_w2(_ensemble(20, hinge=1.0), MD, fit)


@pytest.mark.parametrize("fit", ["reference", "joint"])
@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(N, 3, dtype=DTYPE),
        torch.zeros(4, N, 2, dtype=DTYPE),
        torch.zeros(1, N, 3, dtype=DTYPE),
        torch.zeros(4, N, 3, dtype=torch.long),
    ],
    ids=["2d", "last-dim-2", "one-frame", "integer"],
)
def test_w2_rejects_bad_ensembles(fit, bad):
    with pytest.raises(ValueError):
        pca_w2(bad, MD, fit)
    with pytest.raises(ValueError):
        pca_w2(_ensemble(20, hinge=1.0), bad, fit)


@pytest.mark.parametrize("fit", ["reference", "joint"])
def test_w2_rejects_mismatched_residues(fit):
    with pytest.raises(ValueError, match="same residues"):
        pca_w2(_ensemble(20, hinge=1.0)[:, :5], MD, fit)


# --- pca_w2: the empirical estimator ---------------------------------------------------------------


@pytest.mark.parametrize("fit", ["reference", "joint"])
def test_empirical_agrees_with_gaussian_when_ensembles_differ(fit):
    # Far apart, the two estimators measure the same thing; verified against AlphaFlow's own
    # linear_sum_assignment on real data, where they agree to ~1%.
    wrong = _ensemble(250, loop=3.0, seed=3)
    gaussian = pca_w2(wrong, MD, fit, estimator="gaussian")
    empirical = pca_w2(wrong, MD, fit, estimator="empirical")
    assert empirical == pytest.approx(gaussian, rel=0.15)


@pytest.mark.parametrize("seed", [11, 20, 25, 30])
def test_empirical_carries_more_finite_sample_bias_than_gaussian(seed):
    # Two draws from the same distribution: the true distance is zero, so whatever either
    # estimator reports is sample-size bias, and the empirical solve always carries more of it.
    # The direction holds on every seed checked; the size of the gap does not transfer from real
    # data (0.045 vs 0.353 on 5znj_A, a 567-residue protein) to this 20-residue fixture, where
    # two components capture nearly all the variance and the Gaussian fit is itself noisy.
    same_distribution = _ensemble(250, hinge=3.0, seed=seed)
    gaussian = pca_w2(same_distribution, MD, "reference", estimator="gaussian")
    empirical = pca_w2(same_distribution, MD, "reference", estimator="empirical")
    assert gaussian < empirical


def test_empirical_is_zero_against_itself():
    assert pca_w2(MD, MD, "reference", estimator="empirical") == pytest.approx(0.0, abs=1e-6)


def test_unknown_estimator_raises():
    with pytest.raises(ValueError, match="estimator must be"):
        pca_w2(MD, MD, "reference", estimator="bures")  # type: ignore[arg-type]


def test_w2_scales_down_with_residue_count():
    # The sqrt(N) division is what makes proteins of different sizes comparable: duplicating the
    # structure doubles N and leaves the per-residue distance alone.
    doubled_md = torch.cat([MD, MD], dim=1)
    doubled_wrong = torch.cat([_ensemble(250, loop=3.0, seed=3)] * 2, dim=1)
    single = pca_w2(_ensemble(250, loop=3.0, seed=3), MD, "reference")
    assert pca_w2(doubled_wrong, doubled_md, "reference") == pytest.approx(single, rel=1e-5)
