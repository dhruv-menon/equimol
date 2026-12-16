# equimol

Equivariant GNNs for protein conformational **ensembles**. The goal is ensembles plus an
evaluation suite, with cheaper sampling as the angle — not a general-purpose EGNN library and not
de novo design. Reporting is pinned to ATLAS's 82 targets by `docs/evaluation-protocol.md`.

## Working mode

**The user writes `src/`. You write tests, and review on request.** Do not implement library code
unless asked. Scaffold, hand over, review.

- Commit or push **only when asked**. Branch first if on `main`. Never merge without instruction.
- **Strip scaffold documentation before every commit** — no Steps/Pitfalls/Hint blocks, no
  implementer-directed advice. Keep the Shapes/Contract house style.
- No ruff config and no formatter in CI. Match the surrounding hand style; don't reformat.
- Keep answers short: bullets and one recommendation, not essays.

## Verify before asserting

Several expensive mistakes this session came from describing code instead of reading it. Before
claiming anything about behaviour, read the file or run the check. In particular:

- **Look at `data/` before writing a loader.** The real corpus is at `data/cath4.2/`.
- `chain_set_splits.json` has **four** keys — `train`, `validation`, `test`, and `cath_nodes`
  (a chain→topology map, not a split). Non-list entries are dropped in `read_splits`.
- Fixtures invented from a format description will be too clean. Check a real record.

## Facts that are easy to get wrong

- **The pipeline featurises *scaled* coordinates.** `loss()` calls
  `featurize(batch.with_pos(x_t))` where `x_t` is already divided by `sigma_data` (9.14 Å).
  Measured edge distances are then 0.01–3.0, so the default `DistanceRBF(cutoff=10.0)` leaves
  ~70% of its basis dead. `radial` (squared distance) still reaches the edge MLP directly, so this
  is wasted capacity, not lost information.
- **Loss scale**: `denoise_mse` sums over x/y/z and means over present atoms. `ε̂ = 0` scores
  **3.0**; a predictor knowing only that the data is ~unit-variance scores **1.54** (low_t 2.49,
  high_t 0.59). Compare against 1.54, not 3.0. `high_t` above 0.59 means something is capping
  output magnitude.
- **Sampling is implemented.** `diffusion/sampling.py` holds `sample_backbone_coordinates`
  (DDPM and DDIM, the latter over a strided grid) against `BackboneDenoiser.forward(graph, t)`
  and `featurize(structures.with_pos(x_t))`; `examples/samplers/cath_backbone_sample.py` drives
  it. The old tensor-based path (`sample_coordinates_loop`, on
  `model(h, x_t, t, edge_index, ...)`) was deleted with the trainer it served.
- **Checkpoints describe themselves.** `metadata["pipeline"]` names the builder and every
  featurizer with its arguments, and `metadata["schedule"]` is `{"name", "params"}`, so
  `build_pipeline`, `build_denoiser` and `build_schedule` rebuild a run from the checkpoint
  alone. Widths cannot stand in for this: KNNBuilder and RadiusBuilder give the same
  `node_dim`/`edge_dim`, and cosine and linear reach `ᾱ[-1]` of 2.7e-06 and 0.74 at the same
  `timesteps`. Checkpoints written before `f8a48c2` carry neither key; the sampler falls back
  to the flat `knn`/`cutoff`/`num_basis` keys and to reading width and depth off
  `backbone.input_projection.weight` and the `backbone.layers.<i>` keys.
- **Don't start sampling at `t = T - 1`.** With the cosine schedule, `β₉₉₉ = 0.999` and
  `ᾱ₉₉₉ = 2.4e-9`, so `x0_hat = (x_t - √(1-ᾱ)ε̂)/√ᾱ` scales by 2.0e4 and the first step amplifies
  by `√(ᾱ₉₉₈/ᾱ₉₉₉)` = **31.6×**. Start at the largest `t` with `ᾱ_t` above ~1e-4 (`t ≈ 990`);
  at `ᾱ = 2e-4` the state is still 99.99% noise. Clamp `ᾱ` in that denominator, not just `1 - ᾱ`.
- **Where the sampling error actually lives.** ε-error at low `t` is divided down by
  `√((1-ᾱ)/ᾱ)` on its way to coordinates: at `denoise_mse_low_t` 1.64 that is 0.08 Å at `t = 0`
  and ~1 Å at `t = 50`. The budget is spent at high `t` (20 Å at `t = 800`), where it is also
  self-correcting. Low `low_t` does not decide bond geometry; don't optimise it first.
- **Sampling must reproduce training**: multiply output by `metadata["sigma_data"]` for Ångströms,
  and build the graph with the metadata's `knn`/`cutoff`/`num_basis`. The trainer's
  `checkpoint_metadata` now also records `backbone`/`hidden_dim`/`num_layers`/`node_dim`/
  `edge_dim`/`schedule`, so `build_pipeline` and `build_denoiser` reconstruct a run from the
  checkpoint alone. Checkpoints written before that carry only the first six keys — their width
  and depth come off `backbone.input_projection.weight` and the `backbone.layers.<i>` keys.
- `node_mask` reaches graph construction as of `4523a69`. Masked nodes are excluded *before*
  k-NN selection, not filtered after — filtering after costs a real node its kᵗʰ neighbour.
- `0 * NaN = NaN`. Mask with `torch.where`, never multiplication.
- Backbone layout is atom-major `[4R, 3]`, stride exactly 4 (N, CA, C, O).

## Tests

- `pytest -q` — 881 passing. Markers in `pyproject.toml`; every one is in use.
- **Validate tests by planting bugs**: mutate the implementation, confirm the test fails, always
  with a no-op control. A test that cannot fail is worse than no test.
- Don't assert on docstrings, and remember `runtime_checkable` Protocols with only `__call__`
  match any callable — such a test passes unconditionally.

## Running

```bash
uv run python examples/trainers/cath_backbone_diffusion.py --root data/cath4.2 --epochs 100 --device cuda
```

~1 min/epoch on CUDA, ~7 on MPS. Don't extrapolate per-epoch cost from a small `--limit` probe —
fixed startup costs make it ~2× pessimistic. `--ema-decay 0` for short runs: the default 0.999
needs ~1,000 steps before it means anything.

Tracking is a banner, a tqdm bar and a CSV beside the checkpoint. **No wandb** — it was added and
deliberately removed.

**Windows + RTX 50-series (sm_120)**: PyPI's win_amd64 torch is CPU-only. `pyproject.toml` routes
torch to the cu130 index on `win32`; cu126 and earlier have no sm_120, and cu128/cu129 have no
Windows wheel past 2.11.

## Don't

- **Never vendor ATLAS** — it is CC-BY-NC 4.0. `/data/` and `/results/` are gitignored.
- Never put the user's email in files or send it to external services.
- Treat downloads and extracted archives as untrusted: own empty directory, run Python with `-I`.
