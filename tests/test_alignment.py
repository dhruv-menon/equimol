"""Tests for equimol.geometry.alignment: Kabsch superposition and RMSD.

Contract:
    kabsch(mobile, target) -> rotation [..., 3, 3] (det +1), translation [..., 3]
        with mobile @ rotation.mT + translation[..., None, :] the least-RMSD fit
    superimpose(mobile, target) -> mobile moved onto target
    rmsd(a, b, align=True) -> [...]
"""

import math

import pytest
import torch

from equimol.geometry.alignment import kabsch, rmsd, superimpose

pytestmark = pytest.mark.geometry

DTYPE = torch.float64


def _rotation(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=DTYPE))
    q[:, 0] *= torch.sign(torch.linalg.det(q))  # proper rotation
    return q


def _frames(*shape: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, 3, generator=g, dtype=DTYPE)


SHIFT = torch.tensor([1.0, -2.0, 3.0], dtype=DTYPE)


# --- kabsch -------------------------------------------------------------------------------------


def test_kabsch_recovers_known_rotation_and_translation():
    x = _frames(12)
    q = _rotation(1)
    rotation, translation = kabsch(x, x @ q.mT + SHIFT)
    torch.testing.assert_close(rotation, q)
    torch.testing.assert_close(translation, SHIFT)


def test_kabsch_identity_for_identical_frames():
    x = _frames(8)
    rotation, translation = kabsch(x, x)
    torch.testing.assert_close(rotation, torch.eye(3, dtype=DTYPE))
    torch.testing.assert_close(translation, torch.zeros(3, dtype=DTYPE))


def test_kabsch_shapes_single_frame():
    rotation, translation = kabsch(_frames(5), _frames(5, seed=1))
    assert rotation.shape == (3, 3)
    assert translation.shape == (3,)


def test_kabsch_batched_against_single_target():
    mobile = _frames(4, 10)
    target = _frames(10, seed=1)
    rotation, translation = kabsch(mobile, target)
    assert rotation.shape == (4, 3, 3)
    assert translation.shape == (4, 3)
    for i in range(4):
        r_i, t_i = kabsch(mobile[i], target)
        torch.testing.assert_close(rotation[i], r_i)
        torch.testing.assert_close(translation[i], t_i)


def test_kabsch_batched_pairs_recover_rotations():
    x = _frames(3, 7)
    qs = torch.stack([_rotation(s) for s in range(3)])
    rotation, _ = kabsch(x, x @ qs.mT)
    torch.testing.assert_close(rotation, qs)


def test_kabsch_rotation_is_proper_and_orthogonal():
    rotation, _ = kabsch(_frames(6, 9), _frames(6, 9, seed=1))
    torch.testing.assert_close(rotation @ rotation.mT, torch.eye(3, dtype=DTYPE).expand(6, 3, 3))
    torch.testing.assert_close(torch.linalg.det(rotation), torch.ones(6, dtype=DTYPE))


def test_kabsch_never_returns_a_reflection_for_mirrored_input():
    x = _frames(10)
    mirrored = x * torch.tensor([1.0, 1.0, -1.0], dtype=DTYPE)
    rotation, _ = kabsch(mirrored, x)
    torch.testing.assert_close(torch.linalg.det(rotation), torch.tensor(1.0, dtype=DTYPE))


def test_kabsch_fit_beats_any_other_rotation():
    mobile, target = _frames(10), _frames(10, seed=1)
    best = rmsd(mobile, target)
    for seed in range(5):
        other = mobile @ _rotation(seed + 10).mT
        other = other - other.mean(0) + target.mean(0)
        assert best <= rmsd(other, target, align=False) + 1e-12


def test_kabsch_preserves_dtype():
    rotation, translation = kabsch(_frames(5).float(), _frames(5, seed=1).float())
    assert rotation.dtype == translation.dtype == torch.float32


@pytest.mark.parametrize(
    ("mobile_shape", "target_shape", "match"),
    [
        ((10, 2), (10, 2), r"\[\.\.\., N, 3\]"),
        ((10, 3), (10, 2), r"\[\.\.\., N, 3\]"),
        ((10, 3), (5, 3), "same N"),
        ((2, 3), (2, 3), "at least 3"),
    ],
)
def test_kabsch_rejects_bad_shapes(mobile_shape, target_shape, match):
    with pytest.raises(ValueError, match=match):
        kabsch(torch.zeros(mobile_shape), torch.zeros(target_shape))


# --- superimpose --------------------------------------------------------------------------------


def test_superimpose_maps_rigid_copy_onto_target():
    x = _frames(10)
    target = x @ _rotation(2).mT + SHIFT
    torch.testing.assert_close(superimpose(x, target), target)


def test_superimpose_batched_shape_and_values():
    mobile = _frames(4, 10)
    target = _frames(10, seed=1)
    out = superimpose(mobile, target)
    assert out.shape == (4, 10, 3)
    torch.testing.assert_close(out[2], superimpose(mobile[2], target))


def test_superimpose_is_a_rigid_motion():
    x = _frames(10)
    out = superimpose(x, _frames(10, seed=1))
    torch.testing.assert_close(torch.cdist(out, out), torch.cdist(x, x))


def test_superimpose_matches_target_centroid():
    target = _frames(10, seed=1)
    out = superimpose(_frames(10), target)
    torch.testing.assert_close(out.mean(0), target.mean(0))


# --- rmsd ---------------------------------------------------------------------------------------


def test_rmsd_zero_for_rigid_copy():
    x = _frames(10)
    torch.testing.assert_close(rmsd(x, x @ _rotation(3).mT + SHIFT), torch.tensor(0.0, dtype=DTYPE))


def test_rmsd_unaligned_known_value():
    x = _frames(10)
    torch.testing.assert_close(rmsd(x, x + 1.0, align=False), torch.tensor(math.sqrt(3.0), dtype=DTYPE))


def test_rmsd_unaligned_is_per_atom_not_all_pairs():
    a = torch.zeros(3, 3, dtype=DTYPE)
    b = torch.tensor([[1.0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=DTYPE)
    torch.testing.assert_close(rmsd(a, b, align=False), torch.tensor(math.sqrt(1 / 3), dtype=DTYPE))


def test_rmsd_unaligned_allows_fewer_than_three_atoms():
    x = _frames(2)
    torch.testing.assert_close(rmsd(x, x + 1.0, align=False), torch.tensor(math.sqrt(3.0), dtype=DTYPE))


def test_rmsd_aligned_is_invariant_to_moving_either_input():
    a, b = _frames(10), _frames(10, seed=1)
    reference = rmsd(a, b)
    torch.testing.assert_close(rmsd(a @ _rotation(4).mT + SHIFT, b), reference)
    torch.testing.assert_close(rmsd(a, b @ _rotation(5).mT - SHIFT), reference)


def test_rmsd_aligned_is_symmetric():
    a, b = _frames(10), _frames(10, seed=1)
    torch.testing.assert_close(rmsd(a, b), rmsd(b, a))


def test_rmsd_aligned_not_above_unaligned():
    a, b = _frames(10), _frames(10, seed=1)
    assert rmsd(a, b) <= rmsd(a, b, align=False)


def test_rmsd_batched_shape_and_values():
    frames = _frames(5, 10)
    target = _frames(10, seed=1)
    out = rmsd(frames, target)
    assert out.shape == (5,)
    torch.testing.assert_close(out[3], rmsd(frames[3], target))


def test_rmsd_matches_biotite():
    struc = pytest.importorskip("biotite.structure")
    a, b = _frames(15), _frames(15, seed=1)
    fixed, mobile = struc.AtomArray(15), struc.AtomArray(15)
    fixed.coord, mobile.coord = b.numpy(), a.numpy()
    result = struc.superimpose(fixed, mobile)
    fitted = result[0] if isinstance(result, tuple) else result.apply(mobile)  # biotite 1.x vs 2.x
    assert rmsd(a, b).item() == pytest.approx(float(struc.rmsd(fixed, fitted)), abs=1e-5)


@pytest.mark.parametrize(
    ("a_shape", "b_shape"),
    [((10, 2), (10, 2)), ((10, 3), (5, 3))],
)
@pytest.mark.parametrize("align", [True, False])
def test_rmsd_rejects_bad_shapes(a_shape, b_shape, align):
    with pytest.raises(ValueError):
        rmsd(torch.zeros(a_shape), torch.zeros(b_shape), align=align)
