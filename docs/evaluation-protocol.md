# Ensemble evaluation protocol v1

How equimol scores a predicted ensemble of protein conformations against a molecular-dynamics
reference. This document is the contract: once frozen, numbers produced under it are comparable
across models and across papers. Changes bump the version.

Status: **v1, frozen 2026-12-12**, with §6.1 (PCA W2 conventions) added 2026-12-13 after
reading AlphaFlow's analysis script; it documents conventions rather than changing any, so v1
numbers stand. Deferred items are listed at the end and must not be added
to v1 silently.

## 1. Task

Given one experimental structure of a protein, a model produces M conformations of that same
protein. The protocol scores how well that set reproduces the conformational distribution seen
in an all-atom MD simulation of the same protein.

Sequence and residue count are fixed. Nothing is designed, and no sequence is predicted.

## 2. Targets and splits

- **Benchmark:** ATLAS MD database.
- **Test split:** the 82 ATLAS test targets used by AlphaFlow (full split 1265 train / 39 val /
  82 test; 2 excluded for length). The exact target list is stored in the repository, not
  re-derived at runtime.
- Single chain per target, as in ATLAS.
- Targets are never dropped for being hard. A model that fails on a target scores badly on it.

## 3. Representation

- **Cα only.** All metrics are computed on Cα coordinates, in Å.
- Residues must correspond one to one between the prediction and the reference, in order.
- Any all-atom metric is out of scope for v1 (see Deferred).

RMSF in particular is reported as **Cα RMSF**, which is numerically smaller than the all-atom
RMSF some papers report. Never compare the two.

## 4. Sampling budget

- **M = 250 conformations per target** for the model being scored.
- **Reference:** 1000 frames subsampled from the ATLAS trajectories (3 replicates × 100 ns,
  10k frames each). The subsample is deterministic: a fixed seed and the frame indices stored
  alongside the target list.
- Ensembles with different M are **not comparable**. Every reported number states its M.

## 5. Alignment

- Rigid superposition is Kabsch on Cα (`equimol.geometry.alignment`), always a proper rotation.
- **Both ensembles are aligned once** onto the ATLAS starting structure for that target before
  any metric is computed.
- Metrics that compare two conformations (pairwise RMSD, RMSF) then superimpose each pair or
  each frame as their own definitions require. Measured effect on AlphaFlow's released samples:
  per-pair superposition changes median pairwise RMSD by < 0.01 Å, because the ensembles are
  already in a common frame. The option is documented rather than hidden.

## 6. Core metrics (v1)

Per target, then aggregated across targets as described in §7.

| Metric | Definition | Direction |
| --- | --- | --- |
| Pairwise RMSD | Mean Cα RMSD over all pairs i < j within one ensemble. A measure of spread, computed separately for the prediction and the reference. | Closer to the reference is better |
| Pairwise RMSD r | Pearson r between predicted and reference pairwise RMSD, across targets. Does the model know which proteins are floppy? | Higher |
| Cα RMSF | Per-residue root-mean-square fluctuation about the mean position, after superposition. | Closer to the reference is better |
| Per-target RMSF r | Pearson r between predicted and reference RMSF profiles within a target, then aggregated. Does the model know which residues move? | Higher |
| Global RMSF r | Pearson r over all residues of all targets pooled. | Higher |
| MD PCA W2 | 2-Wasserstein distance between the two ensembles projected onto the first two principal components, **PCA fit on the reference ensemble alone**, divided by sqrt(N). | Lower |
| Joint PCA W2 | Same, with **PCA fit on an equal-weight pool** of reference and predicted frames. | Lower |
| Runtime | Wall-clock seconds to produce one 250-conformation ensemble, with the hardware stated. | Lower |

Both PCA variants are reported. They answer different questions, and papers differ in which
they quote, so quoting only one invites mismatched comparisons.

### 6.1 PCA W2 conventions (added 2026-12-13, after reading AlphaFlow's script)

Earlier versions of this document implied the PCA W2 metrics here *are* AlphaFlow's. They are
not. Their `scripts/analyze_ensembles.py` differs in four ways, and anyone comparing numbers
needs all four:

| | AlphaFlow | This protocol |
| --- | --- | --- |
| Scale | `distmat ** 0.5 / n_atoms ** 0.5 * 10` | divided by sqrt(N); the ×10 is their nm→Å, we are already in Å |
| W2 estimator | exact optimal transport (`linear_sum_assignment`) | Bures–Wasserstein closed form (`estimator="empirical"` reproduces theirs) |
| Reference | R1+R2+R3 pooled, resampled to M frames with seed 137 | **R1 only** (see §4), so R2+R3 stay free for the ceiling |
| Joint basis | 50/50 by frame count, via resampling | reweighted by 1/sqrt(frames), which needs no seed |

The scale factor was the whole of an apparent 60× disagreement; with it, the two estimators
agree to ~1% on real data when ensembles are far apart (3.224 vs 3.190 on 5znj_A).

**The estimators diverge when ensembles are close, and that is why the default is Gaussian.**
Scoring a 250-frame subsample of a trajectory against the trajectory it came from should give
zero. On 5znj_A the Gaussian form gives 0.045; the empirical solve gives 0.353, which is pure
sample-size bias. A metric with a floor that large cannot separate a good model from a perfect
one at M = 250, so `estimator="empirical"` is for reproducing published tables only, never for
scoring. Any empirical number must be quoted with its M.

Because the reference here is R1 alone, these numbers are **not** directly comparable to
AlphaFlow's table; on 5znj_A the pooled reference gives 2.772 against R1's 3.224, a 15% gap.
That is a deliberate trade: comparability for a ceiling.

A profile with no variance makes Pearson r undefined; those targets report `nan` and are
excluded from the aggregate, with the count of exclusions reported.

## 7. Aggregation

- **Median across the 82 targets** is the headline number for every metric, with the
  interquartile range alongside it.
- Global RMSF r is the exception: it pools residues across targets by construction.
- The full per-target table is always produced, so anyone can re-aggregate differently.
- No target weighting, and no removal of outliers.

## 8. Calibration baselines

A score means nothing without the range it sits in. Every results table includes:

- **Ceiling — MD vs MD.** Replicate 1 against replicates 2 and 3 pooled, each side subsampled to
  the same frame count (`AtlasTarget.ceiling_pair`). This is the best a perfect model could
  achieve under finite sampling, and it is not zero. Measured on 5znj_A: pairwise RMSD 3.74 Å,
  RMSF r **0.82**, MD PCA W2 1.108, Joint PCA W2 1.028. The RMSF figure is the cautionary one —
  AlphaFlow reports 0.90 against a single replicate, i.e. *above* the agreement between two runs
  of the same simulation, which is only possible because one replicate is not a converged
  estimate of the truth.
- **Floor 1 — the input structure, repeated.** 250 identical copies of the starting structure.
  Pairwise RMSD and RMSF are 0, which shows what a collapsed model looks like.
- **Floor 2 — the input structure plus isotropic Gaussian noise,** with σ chosen so the mean
  Cα RMSF matches the reference. This scores surprisingly well on spread metrics and badly on
  the PCA metrics, which is the point: it shows which metrics actually test structure.

A model that does not beat Floor 2 on the PCA metrics has not learned anything about
conformational structure, whatever its RMSF correlation says.

## 9. Reporting rules

Every published number states:

1. M, the number of conformations per target, and the reference frame count.
2. Cα or all-atom, for RMSF.
3. Which PCA variant.
4. The target list version and this protocol version.
5. Hardware, for runtime.

## 10. Validation

The protocol implementation is checked against published numbers rather than trusted:

- AlphaFlow-MD+Templates (base), released ensembles, 82 targets × 250 frames:
  equimol gives median pairwise RMSD **2.180 Å** against **2.18** reported in the paper's
  Table 1. Verified 2026-12-12.
- Any future metric added to the core set must be validated the same way before it is reported.

## 11. Deferred (not in v1)

Added only with a version bump, and each needs its own validation against published numbers:

- Contact-based metrics: weak contacts J, transient contacts J, exposed residue J, exposed MI ρ.
- `% PC-sim > 0.5`.
- Root mean W2 distance with its translation and variance contributions.
- All-atom metrics, which require side-chain prediction.
- Backbone validity checks (Cα clash %, Cα break %).
- Per-target bootstrap confidence intervals.
