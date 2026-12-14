"""Tests for the protocol evaluation loop: equimol.metrics.evaluate."""

from __future__ import annotations

import math

import pytest
import torch

from equimol.data.atlas import AtlasTarget
from equimol.metrics import (
    EvaluationResult,
    ceiling,
    collapsed_floor,
    evaluate,
    noise_floor,
    score_target,
    with_runtime,
)
from equimol.metrics.evaluate import _iqr, _pearson
from equimol.structure import ATOM_NAMES, Structure

pytestmark = pytest.mark.metrics

DTYPE = torch.float64
N = 12
CA = ATOM_NAMES.index("CA")

# A hinge: the second half of the chain swings along x, the first half stays put.
HINGE = torch.zeros(N, 3, dtype=DTYPE)
HINGE[N // 2 :, 0] = 1.0
LOOP = torch.zeros(N, 3, dtype=DTYPE)
LOOP[2:4, 1] = 1.0


def _chain() -> torch.Tensor:
    """A straight Cα trace with realistic 3.8 Å spacing."""
    positions = torch.zeros(N, 3, dtype=DTYPE)
    positions[:, 0] = torch.arange(N, dtype=DTYPE) * 3.8
    return positions


def _structure() -> Structure:
    return Structure(
        pos=_chain(),
        z=torch.full((N,), 6),
        atom_name=torch.full((N,), CA),
        residue_index=torch.arange(N),
        residue_type=torch.zeros(N, dtype=torch.long),
        chain_id=torch.zeros(N, dtype=torch.long),
    )


def _ensemble(m: int, hinge: float = 0.0, loop: float = 0.0, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    base = _chain()
    amplitude = hinge * torch.randn(m, 1, 1, generator=g, dtype=DTYPE)
    loop_amplitude = loop * torch.randn(m, 1, 1, generator=g, dtype=DTYPE)
    jitter = 0.02 * torch.randn(m, N, 3, generator=g, dtype=DTYPE)
    return base + jitter + amplitude * HINGE + loop_amplitude * LOOP


def _target(chain: str = "1abc_A", hinge: float = 2.0, frames: int = 60, seed: int = 1) -> AtlasTarget:
    """A target whose three replicates are independent draws from the same hinge motion."""
    return AtlasTarget(
        chain=chain,
        structure=_structure(),
        replicates=tuple(_ensemble(frames, hinge=hinge, seed=seed + i) for i in range(3)),
    )


# --- score_target -----------------------------------------------------------------------------


def test_score_target_reports_every_protocol_metric():
    scores = score_target(_ensemble(50, hinge=2.0, seed=9), _ensemble(80, hinge=2.0, seed=1), _chain(), chain="1abc_A")
    assert scores.chain == "1abc_A"
    assert scores.num_residues == N
    assert scores.num_frames == 50
    for value in (scores.pairwise_rmsd, scores.reference_pairwise_rmsd, scores.mean_rmsf, scores.md_pca_w2):
        assert math.isfinite(value)
    assert scores.rmsf_profile.shape == (N,)
    assert scores.reference_rmsf_profile.shape == (N,)


def test_score_target_is_invariant_to_the_frame_of_the_prediction():
    # The whole point of aligning on `start`: a rigidly rotated ensemble is the same ensemble.
    prediction = _ensemble(50, hinge=2.0, seed=9)
    reference = _ensemble(80, hinge=2.0, seed=1)
    angle = torch.tensor(0.7, dtype=DTYPE)
    rotation = torch.tensor(
        [[torch.cos(angle), -torch.sin(angle), 0.0], [torch.sin(angle), torch.cos(angle), 0.0], [0.0, 0.0, 1.0]],
        dtype=DTYPE,
    )
    moved = prediction @ rotation.mT + torch.tensor([10.0, -4.0, 7.0], dtype=DTYPE)

    first = score_target(prediction, reference, _chain())
    second = score_target(moved, reference, _chain())
    assert second.md_pca_w2 == pytest.approx(first.md_pca_w2, rel=1e-6)
    assert second.pairwise_rmsd == pytest.approx(first.pairwise_rmsd, rel=1e-6)


def test_pairwise_rmsd_does_not_drift_with_frame_count():
    # Pairwise RMSD is a mean over pairs, so subsampling the reference changes the precision of
    # the estimate but not what it estimates. This is why capping is a cost measure only.
    prediction = _ensemble(400, hinge=2.0, seed=9)
    reference = _ensemble(400, hinge=2.0, seed=1)
    coarse = score_target(prediction, reference, _chain(), spread_frames=50)
    fine = score_target(prediction, reference, _chain(), spread_frames=400)
    assert coarse.reference_pairwise_rmsd == pytest.approx(fine.reference_pairwise_rmsd, rel=0.1)


def test_the_smaller_ensemble_caps_the_spread_comparison():
    # A 1000-frame reference must not be compared against a 250-frame prediction at full size.
    prediction = _ensemble(40, hinge=2.0, seed=9)
    reference = _ensemble(400, hinge=2.0, seed=1)
    asked_for_many = score_target(prediction, reference, _chain(), spread_frames=400)
    asked_for_forty = score_target(prediction, reference, _chain(), spread_frames=40)
    assert asked_for_many.reference_pairwise_rmsd == pytest.approx(asked_for_forty.reference_pairwise_rmsd)


def test_score_target_rejects_a_mismatched_start():
    with pytest.raises(ValueError, match="start must have shape"):
        score_target(_ensemble(10, hinge=1.0), _ensemble(10, hinge=1.0), _chain()[:-1])


def test_matching_ensemble_beats_wrong_direction():
    reference = _ensemble(200, hinge=2.0, seed=1)
    matching = score_target(_ensemble(100, hinge=2.0, seed=9), reference, _chain())
    wrong = score_target(_ensemble(100, loop=2.0, seed=9), reference, _chain())
    assert matching.md_pca_w2 < wrong.md_pca_w2
    assert matching.rmsf_r > wrong.rmsf_r


# --- evaluate ---------------------------------------------------------------------------------


def test_evaluate_scores_every_target():
    targets = [_target("1abc_A"), _target("2def_B", seed=5)]
    predictions = {t.chain: _ensemble(50, hinge=2.0, seed=20) for t in targets}
    result = evaluate(targets, predictions, num_reference_frames=60)
    assert len(result) == 2
    assert [s.chain for s in result.scores] == ["1abc_A", "2def_B"]


def test_evaluate_refuses_to_skip_a_missing_target():
    # Protocol §2: targets are never dropped, so a missing prediction is an error, not a skip.
    targets = [_target("1abc_A"), _target("2def_B", seed=5)]
    with pytest.raises(KeyError, match="2def_B"):
        evaluate(targets, {"1abc_A": _ensemble(50, hinge=2.0)}, num_reference_frames=60)


def test_summary_reports_medians_and_cross_target_metrics():
    targets = [_target(f"{i}abc_A", hinge=1.0 + i, seed=i) for i in range(5)]
    predictions = {t.chain: _ensemble(50, hinge=1.0 + i, seed=30 + i) for i, t in enumerate(targets)}
    summary = evaluate(targets, predictions, num_reference_frames=60).summary()

    assert summary["targets"] == 5
    assert math.isfinite(summary["pairwise_rmsd"])
    assert math.isfinite(summary["pairwise_rmsd_iqr"])
    # Predictions share each target's flexibility, so the across-target ranking must be recovered.
    assert summary["pairwise_rmsd_r"] > 0.9
    assert -1.0 <= summary["global_rmsf_r"] <= 1.0


def test_summary_counts_undefined_correlations_instead_of_hiding_them():
    targets = [_target("1abc_A")]
    flat = _structure().pos.expand(50, N, 3)  # no motion at all, so RMSF r is undefined
    summary = evaluate(targets, {"1abc_A": flat}, num_reference_frames=60).summary()
    assert summary["rmsf_r_excluded"] == 1.0
    assert math.isnan(summary["rmsf_r"])


def test_summary_on_nothing_raises():
    with pytest.raises(ValueError, match="no targets"):
        EvaluationResult(scores=()).summary()


def test_rows_gives_one_entry_per_target():
    targets = [_target("1abc_A"), _target("2def_B", seed=5)]
    predictions = {t.chain: _ensemble(50, hinge=2.0, seed=20) for t in targets}
    rows = evaluate(targets, predictions, num_reference_frames=60).rows()
    assert len(rows) == 2
    assert rows[0]["chain"] == "1abc_A"
    assert "md_pca_w2" in rows[0]


def test_with_runtime_attaches_seconds():
    targets = [_target("1abc_A")]
    result = evaluate(targets, {"1abc_A": _ensemble(50, hinge=2.0)}, num_reference_frames=60)
    timed = with_runtime(result, {"1abc_A": 12.5})
    assert timed.scores[0].runtime_seconds == 12.5
    assert timed.summary()["runtime_seconds"] == 12.5


# --- calibration baselines --------------------------------------------------------------------


def test_ceiling_is_not_zero_but_beats_a_wrong_model():
    targets = [_target("1abc_A")]
    top = ceiling(targets, num_frames=60)
    wrong = evaluate(targets, {"1abc_A": _ensemble(60, loop=2.0, seed=40)}, num_reference_frames=60)
    assert top.scores[0].md_pca_w2 > 0.0
    assert top.scores[0].md_pca_w2 < wrong.scores[0].md_pca_w2


def test_collapsed_floor_has_no_spread():
    floor = collapsed_floor([_target("1abc_A")], num_frames=50, num_reference_frames=60)
    assert floor.scores[0].pairwise_rmsd == pytest.approx(0.0, abs=1e-6)
    assert floor.scores[0].mean_rmsf == pytest.approx(0.0, abs=1e-6)
    assert math.isnan(floor.scores[0].rmsf_r)


def test_noise_floor_matches_the_reference_rmsf():
    # The floor only means something if its spread really is matched to the reference.
    target = _target("1abc_A", hinge=2.0)
    floor = noise_floor([target], num_frames=250, num_reference_frames=60)
    scores = floor.scores[0]
    assert scores.mean_rmsf == pytest.approx(scores.reference_mean_rmsf, rel=0.05)


def test_noise_floor_is_beaten_on_pca_by_a_model_with_the_right_structure():
    # The point of Floor 2: right amount of motion, wrong structure. A model that moves the right
    # residues must beat it on the PCA metrics even though both have the right RMSF.
    target = _target("1abc_A", hinge=2.0)
    floor = noise_floor([target], num_frames=200, num_reference_frames=60)
    good = evaluate([target], {"1abc_A": _ensemble(200, hinge=2.0, seed=50)}, num_reference_frames=60)
    assert good.scores[0].md_pca_w2 < floor.scores[0].md_pca_w2


def test_noise_floor_is_deterministic_given_a_seed():
    target = _target("1abc_A")
    first = noise_floor([target], num_frames=100, num_reference_frames=60, seed=3)
    second = noise_floor([target], num_frames=100, num_reference_frames=60, seed=3)
    assert first.scores[0].md_pca_w2 == pytest.approx(second.scores[0].md_pca_w2)


# --- aggregation helpers ------------------------------------------------------------------------


def test_iqr_matches_a_hand_computed_case():
    assert _iqr([1.0, 2.0, 3.0, 4.0]) == pytest.approx(2.0)  # median(3,4) - median(1,2)


def test_iqr_is_nan_when_there_are_too_few_targets():
    assert math.isnan(_iqr([1.0, 2.0, 3.0]))


def test_pearson_drops_nan_pairs():
    clean = _pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
    with_nan = _pearson([1.0, 2.0, 3.0, 9.0], [2.0, 4.0, 6.0, float("nan")])
    assert clean == pytest.approx(1.0)
    assert with_nan == pytest.approx(clean)


def test_pearson_is_nan_for_a_flat_input():
    assert math.isnan(_pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))


def test_pearson_requires_matching_lengths():
    with pytest.raises(ValueError):
        _pearson([1.0, 2.0], [1.0])
