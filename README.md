![equimol banner](assets/figures/equimol-banner.png)

# Equimol

[![tests](https://github.com/dhruv-menon/equimol/actions/workflows/tests.yml/badge.svg)](https://github.com/dhruv-menon/equimol/actions/workflows/tests.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Equimol is a PyTorch library for learning, sampling, and evaluating molecular conformational distributions.**

Equimol brings together equivariant neural networks, energy-based modelling and generative methods to study molecular conformations. It provides a unified environment for learning potential energy surfaces, training coordinate diffusion models and evaluating conformational ensembles against molecular dynamics (MD) simulations.

<p align="center">
  <img src="assets/figures/equimol-conformations.webp" width="760" alt="Gold backbone moving through a set of teal reference conformations of ATLAS protein 6h49_A">
  <br>
  <sub>ATLAS 6h49_A · 157 residues · 100 ns of MD. Gold shows snapshots ordered along the first principal component. Teal shows four other snapshots from the same trajectory.</sub>
</p>

The evaluation tools are model-agnostic: you can score predictions from any method using Cα coordinates alone.

> **Sampling status**
> The backbone sampler generates a structure of a specified length from a trained checkpoint. Sampling alternative conformations conditioned on an input structure is in development.

## Table of contents

- [Installation](#installation)
- [Getting started with ATLAS](#getting-started-with-atlas)
- [Generating protein backbones](#generating-protein-backbones)
- [Evaluation](#evaluation)
  - [Evaluate your own ensemble](#evaluate-your-own-ensemble)
  - [ATLAS benchmark](#atlas-benchmark)
- [Training](#training)
  - [Train a backbone denoiser](#train-a-backbone-denoiser)
  - [Build an equivariant model](#build-an-equivariant-model)
- [Development](#development)
- [Citation](#citation)

## Installation

Use Python 3.10 or later and [uv](https://docs.astral.sh/uv/getting-started/installation/). The development environment includes the dependencies for the examples and tests.

```bash
git clone https://github.com/dhruv-menon/equimol.git
cd equimol
uv sync --locked --group dev
```

For the library alone, run `python -m pip install .` from the repository root in a fresh environment.

## Getting started with ATLAS

**How closely do independent simulations of the same protein agree?** Compare the first MD replicate of the protein above with the other two pooled together. This gives you a baseline for interpreting a model's scores.

Run `uv run python` from the repository root and paste the following code. The first run downloads the [ATLAS](https://www.dsimb.inserm.fr/ATLAS/) analysis archive for `6h49_A` and caches the Cα coordinates under `data/atlas/cache/`. A CPU is sufficient.

```python
from equimol.data.atlas import load_target
from equimol.geometry.alignment import superimpose
from equimol.metrics import pairwise_rmsd, pca_w2, rmsf_correlation

target = load_target("6h49_A", root="data/atlas")
r1, pooled = target.ceiling_pair(num_frames=100)
reference = superimpose(r1, target.structure.pos)
samples = superimpose(pooled, target.structure.pos)

print(f"R1 spread       {pairwise_rmsd(reference):.3f} Å")
print(f"R2 + R3 spread  {pairwise_rmsd(samples):.3f} Å")
print(f"RMSF Pearson r  {rmsf_correlation(samples, reference):.3f}")
for fit in ("reference", "joint"):
    distance = pca_w2(samples, reference, fit=fit)
    print(f"{fit:9} W2    {distance:.3f} Å")

from equimol.io import save_pdb
save_pdb(target.structure, "6h49_A.pdb", frames=samples)
```

Example output with 100 frames per side, rounded to three decimals.

```text
R1 spread       3.769 Å
R2 + R3 spread  3.289 Å
RMSF Pearson r  0.994
reference W2    1.262 Å
joint     W2    1.230 Å
```

The simulations agree closely on **which residues fluctuate most** (r = 0.994). They differ in **how far apart the conformations are**. On average, two frames from the first replicate are 0.48 Å farther apart than two frames from the pooled replicates.

Open `6h49_A.pdb` in a molecular viewer to inspect the 100 aligned Cα conformations from the pooled replicates.

## Generating protein backbones

This example requires a checkpoint from the [backbone denoiser trainer](#train-a-backbone-denoiser). If you are starting from scratch, train the model first, then return here.

Use the trained checkpoint to generate an 80-residue backbone with DDIM. The output PDB contains N, Cα, C and O coordinates. Add `--gif trajectory.gif` to visualise the denoising steps.

```bash
uv run python examples/samplers/protein_backbone_sample.py \
    --checkpoint checkpoints/denoiser.pt \
    --num-residues 80 \
    --sampler ddim \
    --output backbone.pdb
```

See the [denoising example](examples/samplers/protein_backbone_denoise.py) for an existing backbone.

## Evaluation

### Evaluate your own ensemble

Start with a floating-point tensor of shape `[frames, residues, 3]` in ångströms, with one Cα per residue. Match residue identities and order to the reference before aligning. The two ensembles can have different frame counts.

For example, to score predictions for the ATLAS protein above, save your tensor as `predictions.pt` and continue in the same session.

```python
import torch

predicted = torch.load("predictions.pt", map_location="cpu", weights_only=True)
start = target.structure.pos
samples = superimpose(predicted.to(start), start)
reference = superimpose(target.reference(), start)

print("RMSF correlation", rmsf_correlation(samples, reference).item())
print("MD PCA W2 (Å)", pca_w2(samples, reference, fit="reference").item())
print("Joint PCA W2 (Å)", pca_w2(samples, reference, fit="joint").item())
```

| Question | Metric | Interpretation |
| --- | --- | --- |
| How diverse is each ensemble? | `pairwise_rmsd(x)` | Mean RMSD over distinct frame pairs after pairwise alignment. Look for similar values across ensembles. |
| Which residues are flexible? | `rmsf(x)` | One fluctuation amplitude in Å per residue. |
| Do the same residues move most? | `rmsf_correlation(x, ref)` | Pearson correlation of the two RMSF profiles. A constant profile gives `nan`. |
| Does the model capture the dominant MD motions? | `pca_w2(x, ref, fit="reference")` | Lower is better in the first two principal components of MD. |
| What if the model moves along different directions? | `pca_w2(x, ref, fit="joint")` | Both ensembles contribute equally to the choice of axes. Lower is better. |

**Align both ensembles to the same structure before calling `pca_w2`.** The default estimator compares Gaussian fits in the projected space and divides the distance by the square root of the residue count. Use `estimator="empirical"` for optimal transport between the projected samples. The estimators can differ substantially at small sample sizes.

### ATLAS benchmark

The [evaluation protocol](docs/evaluation-protocol.md) specifies 250 predictions and 1,000 reference frames per protein across [82 test targets](src/equimol/data/atlas_test_targets.txt). The [loader](src/equimol/data/atlas.py) takes the reference from replicate 1 by default. Use `target.ceiling_pair()` to compare replicate 1 with pooled replicates 2 and 3. The introductory example uses fewer frames for speed.

**Metric validation.** The repository [reports](docs/evaluation-protocol.md#10-validation) a median pairwise Cα RMSD of **2.180 Å** on the released AlphaFlow-MD+Templates base ensembles (82 targets × 250 frames). [Jing et al. (Table 1)](https://proceedings.mlr.press/v235/jing24a.html) report **2.18 Å**. This checks Equimol's calculation on AlphaFlow samples. It does not measure the performance of an Equimol sampler.

## Training

### Train a backbone denoiser

Train a coordinate denoiser on a directory containing at least two protein PDB files for the training and validation split. Replace `data/pdb` with your directory. The trainer saves the best validation checkpoint and a separate `.last.pt` checkpoint.

```bash
uv run python examples/trainers/protein_backbone_denoiser.py \
    --pdb-dir data/pdb \
    --checkpoint-path checkpoints/denoiser.pt
```

Pass `checkpoints/denoiser.pt` to the [sampler](#generating-protein-backbones) after training.

### Build an equivariant model

Use `target` from [the ATLAS example](#getting-started-with-atlas) to build a 16-nearest-neighbour graph. Each node encodes residue identity and each edge encodes distance using 32 radial basis functions.

```python
from equimol import backbones
from equimol.pipeline import DistanceRBF, GraphPipeline, KNNBuilder, ResidueTypeOneHot
from equimol.structure import StructureBatch

pipeline = GraphPipeline(
    builder=KNNBuilder(16),
    node_featurizers=[ResidueTypeOneHot()],
    edge_featurizers=[DistanceRBF(num_basis=32, cutoff=10.0)],
)
graph = pipeline(StructureBatch.from_structures([target.structure]))
model = backbones.build(
    "egnn", in_dim=pipeline.node_dim, edge_dim=pipeline.edge_dim, hidden_dim=128
)
out = model(graph)
print(out.scalars.shape, out.pos.shape)
```

For `6h49_A`, the [EGNN](src/equimol/backbones/egnn.py) returns invariant features of shape `[157, 128]` and updated coordinates of shape `[157, 3]`. This model starts with random weights. To use a local structure, replace `target.structure` with `load_pdb("protein.pdb").ca_only()` from [equimol.io](src/equimol/io/pdb.py).

### Molecular regression

The [QM9](examples/trainers/qm9_regression.py) and [revised MD17](examples/trainers/md17_regression.py) examples cover molecular properties and energy/force regression.

## Development

Run `uv run pytest -q` for the full suite. For the ensemble metrics and alignment tests alone, run

```bash
uv run pytest -q tests/test_alignment.py tests/test_ensemble_metrics.py tests/test_pca_w2.py
```

Equimol is experimental research software. APIs and checkpoint formats may change.

## Citation

If you use Equimol, cite [this repository](https://github.com/dhruv-menon/equimol) and include the commit hash. For results based on ATLAS, cite Vander Meersche et al. and acknowledge the dataset licence.

## Licence

Equimol is released under the [Apache License 2.0](LICENSE). [ATLAS](https://www.dsimb.inserm.fr/ATLAS/) data are distributed separately under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## References

- Satorras, Hoogeboom, and Welling. E(n) Equivariant Graph Neural Networks.
- Jing, Berger, and Jaakkola. AlphaFold Meets Flow Matching for Generating Protein Ensembles.
- Vander Meersche et al. ATLAS: protein flexibility description from atomistic molecular dynamics simulations.
- Geiger and Smidt. e3nn: Euclidean Neural Networks.
- Flamary et al. POT: Python Optimal Transport.
