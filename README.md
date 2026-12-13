![equimol banner](assets/figures/equimol-banner.png)

# equimol

[![tests](https://github.com/dhruv-menon/equimol/actions/workflows/tests.yml/badge.svg)](https://github.com/dhruv-menon/equimol/actions/workflows/tests.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Equimol is a library for learning, sampling, and evaluating molecular conformational distributions.

[Quickstart](#quickstart) | [Evaluating an ensemble](#evaluating-an-ensemble) | [Examples](#examples) | [Citing](#citing)

Its flagship task is protein conformational ensembles: given one structure, produce the set of
conformations the protein actually visits, and score that set against molecular dynamics. The
evaluation protocol is a first-class part of the library, not an afterthought — see
[docs/evaluation-protocol.md](docs/evaluation-protocol.md).

<p align="center">
  <img src="assets/figures/equimol-conformations.webp" alt="A protein sweeping through its conformational ensemble" width="760">
</p>

<p align="center">
  <sub>
    ATLAS target <code>6h49_A</code>, 157 residues, from a 100 ns all-atom MD replicate. Gold is a
    single conformation sweeping along the ensemble's first principal component; teal are four
    further conformations drawn from across the same ensemble. Every frame is a real MD snapshot.
  </sub>
</p>

## What works today

| | Status |
| --- | --- |
| PDB → `Structure` → `StructureBatch`, and back out to multi-model PDB | ✅ `equimol.io` |
| Graph construction: k-NN / radius builders, residue and distance featurizers | ✅ `equimol.pipeline` |
| Equivariant backbones behind one contract | ✅ `equimol.backbones` (EGNN) |
| Ensemble metrics: pairwise RMSD, RMSF, RMSF correlation, PCA W2 | ✅ `equimol.metrics` |
| Rigid superposition and RMSD | ✅ `equimol.geometry.alignment` |
| Energy/force and property regression, coordinate diffusion | ✅ `equimol.tasks`, `equimol.diffusion` |
| ATLAS reference-data loader | ✅ `equimol.data.atlas` |
| Conformational ensemble sampler | 🚧 in progress |

Metric validation: `equimol.metrics` reproduces AlphaFlow's reported ATLAS pairwise RMSD from
their released ensembles — 2.180 Å against 2.18 in their Table 1, over 82 targets × 250 frames.

## Installation

```bash
uv sync --group dev
uv run pytest -q
```

The core install needs PyTorch, PyTorch Geometric, NumPy, Biotite, e3nn and POT. Optional extras:

- `equimol[viz]`: backbone trajectory GIFs (`equimol.visualization`)
- `equimol[examples]`: everything the scripts in `examples/` import

For CUDA training, install a CUDA-enabled PyTorch build in the local environment before running
the trainers.

## Quickstart

Structures become graphs through a `GraphPipeline`, and any backbone consumes the result:

```python
import torch

from equimol import backbones
from equimol.io import load_pdb
from equimol.pipeline import DistanceRBF, GraphPipeline, KNNBuilder, ResidueTypeOneHot, SequenceSeparation
from equimol.structure import StructureBatch

structures = StructureBatch.from_structures([load_pdb("protein.pdb").ca_only()])

pipeline = GraphPipeline(
    builder=KNNBuilder(16),
    node_featurizers=[ResidueTypeOneHot()],
    edge_featurizers=[SequenceSeparation(), DistanceRBF(num_basis=32, cutoff=10.0)],
)
graph = pipeline(structures)

model = backbones.build("egnn", in_dim=pipeline.node_dim, edge_dim=pipeline.edge_dim, hidden_dim=128)
out = model(graph)

out.scalars  # [N, 128] invariant node features
out.pos      # [N, 3] updated positions
```

Every backbone takes a `GraphBatch` and returns a `BackboneOutput`, and declares what it
produces (`scalar_dim`, `vector_dim`, `updates_positions`, `irreps_out`) plus its symmetry group,
so a head can reject an incompatible backbone when it is built. `backbones.available()` lists
what is registered.

## Evaluating an ensemble

Metrics are pure functions on Cα coordinates `[frames, residues, 3]`, with no models or datasets
involved:

```python
from equimol.metrics import pairwise_rmsd, pca_w2, rmsf, rmsf_correlation

pairwise_rmsd(samples)                  # conformational spread, compare with the reference's
rmsf(samples)                           # [N] per-residue fluctuation
rmsf_correlation(samples, md)           # does it move the right residues?
pca_w2(samples, md, fit="reference")    # distance in the reference's PCA subspace
pca_w2(samples, md, fit="joint")        # ...and in the equal-weight joint subspace
```

Read [docs/evaluation-protocol.md](docs/evaluation-protocol.md) before quoting any of these:
it fixes the sample counts, alignment, aggregation and calibration baselines that make numbers
comparable across models and papers.

## Examples

```bash
uv run python examples/trainers/qm9_regression.py --datapath data/qm9 --target mu
uv run python examples/trainers/md17_regression.py --datapath data/rmd17 --molecule aspirin --splits 1
uv run python examples/trainers/protein_backbone_denoiser.py --pdb-dir data/cath/dompdb
uv run python examples/samplers/protein_backbone_denoise.py --help
```

## Status

`equimol` is experimental research software. APIs, examples, and checkpoints may change quickly.
Parts of `equimol.models` and `equimol.adapters` predate the `pipeline` / `backbones` contract and
will be retired.

## Citing

Citation metadata is in progress. For now, cite the repository URL if you use `equimol` in early
work.

## License

`equimol` is released under the [Apache License 2.0](LICENSE).

## References

- Satorras, Hoogeboom, and Welling. E(n) Equivariant Graph Neural Networks.
- Jing, Berger, and Jaakkola. AlphaFold Meets Flow Matching for Generating Protein Ensembles.
- Vander Meersche et al. ATLAS: protein flexibility description from atomistic molecular dynamics simulations.
- Geiger and Smidt. e3nn: Euclidean Neural Networks.
- Flamary et al. POT: Python Optimal Transport.
