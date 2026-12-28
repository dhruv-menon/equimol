# --------------------------------------------------------
#  █▀▀▀▀ ▄▀▀▀▄ █   █ ▀█▀ █▄ ▄█ ▄▀▀▀▄ █
#  █▀▀▀  █ ▀▄▀ █   █  █  █ ▀ █ █   █ █
#  ▀▀▀▀▀  ▀▀ ▀  ▀▀▀  ▀▀▀ ▀   ▀  ▀▀▀  ▀▀▀▀▀
#
# equimol: equivariant graph neural networks for molecules and proteins
# Author: Dhruv Menon
#
# Apache License 2.0. See LICENSE in the repo root.
# Copyright (c) 2026 Dhruv Menon
# --------------------------------------------------------

"""Sample protein backbones for a CATH test-chain sequence."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Callable

import torch

from equimol.backbones import build as build_backbone
from equimol.backbones.nequip import LEGACY_OPTIONS
from equimol.data.cath import CHAIN_SET, CHAIN_SET_SPLITS, parse_chain, read_chain_set, read_splits
from equimol.diffusion import sample_backbone_coordinates
from equimol.diffusion.schedules import (
    DiffusionSchedule,
    cosine_beta_schedule,
    linear_beta_schedule,
)
from equimol.graphs import GraphBatch
from equimol.io import write_backbone_pdb
from equimol.models import BackboneDenoiser
from equimol.pipeline import (
    BackboneAtomOneHot,
    BackboneBondDistance,
    BondedFlag,
    DistanceRBF,
    GraphPipeline,
    KNNBuilder,
    RadiusBuilder,
    ResidueTypeOneHot,
    SequenceSeparation,
)
from equimol.structure import StructureBatch

Denoiser = Callable[[GraphBatch, torch.Tensor], torch.Tensor]


def pick_device(requested: str) -> torch.device:
    """Resolve "auto" to CUDA, then MPS, then CPU."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


COMPONENTS = {
    "BackboneAtomOneHot": BackboneAtomOneHot,
    "BackboneBondDistance": BackboneBondDistance,
    "BondedFlag": BondedFlag,
    "KNNBuilder": KNNBuilder,
    "RadiusBuilder": RadiusBuilder,
    "ResidueTypeOneHot": ResidueTypeOneHot,
    "SequenceSeparation": SequenceSeparation,
    "DistanceRBF": DistanceRBF,
}


def build_pipeline(metadata: dict) -> GraphPipeline:
    if "pipeline" in metadata:
        spec = metadata["pipeline"]

        def make(entry: dict):
            name = entry["name"]
            if name not in COMPONENTS:
                raise ValueError(f"Unknown pipeline component {name!r}")
            return COMPONENTS[name](**entry["params"])

        pipeline = GraphPipeline(
            builder=make(spec["builder"]),
            node_featurizers=[make(entry) for entry in spec["node_featurizers"]],
            edge_featurizers=[make(entry) for entry in spec["edge_featurizers"]],
        )
    else:
        pipeline = GraphPipeline(
            builder=KNNBuilder(metadata["knn"]),
            node_featurizers=[ResidueTypeOneHot()],
            edge_featurizers=[DistanceRBF(num_basis=metadata["num_basis"], cutoff=metadata["cutoff"])],
        )
    for name in ("node_dim", "edge_dim"):
        if name in metadata and getattr(pipeline, name) != metadata[name]:
            raise ValueError(f"Rebuilt pipeline {name} does not match the checkpoint")
    return pipeline


def build_denoiser(metadata: dict, pipeline: GraphPipeline) -> BackboneDenoiser:
    """Rebuild the denoiser a checkpoint's weights belong to.

    A checkpoint written before the radial and normalisation correction records none of
    ``radial_init``, ``normalization`` or ``gate_activation``, and its weights have
    neither the EquivariantRMSNorm gains nor the RadialMLP layout. Defaulting the
    missing keys to LEGACY_OPTIONS rebuilds the architecture it was trained as, so it
    still loads strictly; a checkpoint that names them is rebuilt as it names itself.
    """
    backbone_options = {}
    if metadata["backbone"] == "painn2" and metadata.get("tensor_dim") is not None:
        backbone_options["tensor_dim"] = metadata["tensor_dim"]
    if metadata["backbone"] == "nequip-e3":
        backbone_options["irreps_target"] = metadata.get("irreps_target")
        for option, legacy in LEGACY_OPTIONS.items():
            backbone_options[option] = metadata.get(option, legacy)
    backbone = build_backbone(
        metadata["backbone"],
        in_dim=pipeline.node_dim + metadata["time_dim"],
        edge_dim=pipeline.edge_dim,
        hidden_dim=metadata["hidden_dim"],
        num_layers=metadata["num_layers"],
        **backbone_options,
    )
    return BackboneDenoiser(backbone, time_dim=metadata["time_dim"])


SCHEDULES = {"cosine": cosine_beta_schedule, "linear": linear_beta_schedule}


def build_schedule(metadata: dict, device: torch.device) -> DiffusionSchedule:
    spec = metadata.get("schedule", "cosine")
    name, params = (spec, {}) if isinstance(spec, str) else (spec["name"], spec["params"])
    if name not in SCHEDULES:
        raise ValueError(f"Unknown schedule {name!r}")
    return SCHEDULES[name](metadata["timesteps"], device=device, **params)


def load_run(
    checkpoint_path: Path,
    device: torch.device,
    *,
    weights: str = "ema",
) -> tuple[BackboneDenoiser, GraphPipeline, DiffusionSchedule, dict]:
    if weights not in ("ema", "raw"):
        raise ValueError(f"weights must be 'ema' or 'raw', got {weights!r}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = dict(checkpoint["metadata"])
    ema = checkpoint.get("ema")
    state = ema if weights == "ema" and ema is not None else checkpoint["model"]
    if "backbone" not in metadata:
        metadata.update(
            backbone="egnn",
            hidden_dim=state["backbone.input_projection.weight"].shape[0],
            num_layers=len({key.split(".")[2] for key in state if key.startswith("backbone.layers.")}),
        )
    pipeline = build_pipeline(metadata).to(device).eval()
    model = build_denoiser(metadata, pipeline)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), pipeline, build_schedule(metadata, device), metadata


def clip_x0_prediction(
    model: Denoiser, schedule: DiffusionSchedule, limit: float,
) -> Denoiser:
    """Return the noise prediction implied by a clipped clean estimate."""
    def predict(graph: GraphBatch, timesteps: torch.Tensor) -> torch.Tensor:
        alpha_bar = schedule.alpha_bars[timesteps[graph.batch]].unsqueeze(-1)
        signal = alpha_bar.sqrt()
        noise_scale = (1 - alpha_bar).sqrt()
        epsilon = model(graph, timesteps)
        clean = (graph.x - noise_scale * epsilon) / signal
        return (graph.x - signal * clean.clamp(-limit, limit)) / noise_scale

    return predict


def template_batch(
    root: Path,
    chain: str | None,
    samples: int,
    device: torch.device,
) -> tuple[StructureBatch, str]:
    names = read_splits(root / CHAIN_SET_SPLITS).get("test", [])
    if not names:
        raise ValueError("The CATH test split is empty")
    name = names[0] if chain is None else chain
    if name not in names:
        raise ValueError(f"Chain {name!r} is not in the CATH test split")
    record = next(read_chain_set(root / CHAIN_SET, names={name}), None)
    if record is None:
        raise ValueError(f"Chain {name!r} is missing from {root / CHAIN_SET}")
    template = parse_chain(record)
    return StructureBatch.from_structures([template] * samples).to(device), name


def highest_usable_timestep(schedule: DiffusionSchedule, alpha_bar_floor: float = 1e-4) -> int:
    usable = (schedule.alpha_bars >= alpha_bar_floor).nonzero().flatten()
    if not usable.numel():
        raise ValueError("No timestep meets --alpha-bar-floor")
    return int(usable[-1])


def timestep_grid(start_t: int, steps: int) -> list[int]:
    if start_t == 0:
        return [0]
    intervals = min(steps - 1, start_t)
    return [start_t * index // intervals for index in range(intervals, -1, -1)]


def write_samples(
    coordinates: torch.Tensor,
    structures: StructureBatch,
    out_dir: Path,
    stem: str,
) -> list[Path]:
    if "/" in stem or "\\" in stem:
        raise ValueError(f"Invalid sample filename stem {stem!r}")
    paths = [out_dir / f"{stem}_{index:03d}.pdb" for index in range(structures.num_structures)]
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Sample already exists: {path}")
    if not torch.isfinite(coordinates).all():
        raise ValueError("Sampling produced non-finite coordinates")

    for path, structure in zip(paths, structures.with_pos(coordinates).to_structures()):
        write_backbone_pdb(
            path,
            structure.pos.reshape(-1, 4, 3),
            atom_mask=None if structure.node_mask is None else structure.node_mask.reshape(-1, 4),
            residue_types=structure.residue_type[::4],
            residue_index=structure.residue_index[::4] + 1,
        )
    return paths


HELICAL_DIHEDRAL_RANGE = (30.0, 80.0)


def report_handedness(coordinates: torch.Tensor, structures: StructureBatch) -> float:
    """Fraction of helical-range CA dihedrals that are right-handed, or nan if none.

    Shapes:
        - coordinates: [4R, 3] in angstroms, atom-major with stride 4.

    Contract:
        - Measure the CA(i..i+3) dihedral over four consecutive residues of one
          structure, all four CA atoms present, and keep those whose magnitude
          falls in HELICAL_DIHEDRAL_RANGE, where the sign distinguishes a
          right-handed helix from its mirror image. Return the positive fraction.
        - Native backbones score ~0.93. A reflection-invariant model scores ~0.5:
          every other measure here is blind to that, so report it beside them.
    """
    alpha_carbons = coordinates.reshape(-1, 4, 3)[:, 1]
    mask = structures.node_mask
    present = (
        torch.ones(len(alpha_carbons), dtype=torch.bool)
        if mask is None
        else mask.reshape(-1, 4)[:, 1]
    )
    sample = structures.batch[1::4]

    windows = torch.arange(len(alpha_carbons) - 3)
    if not windows.numel():
        return float("nan")
    keep = present[windows]
    for offset in range(1, 4):
        keep = keep & present[windows + offset] & (sample[windows + offset] == sample[windows])
    windows = windows[keep]
    if not windows.numel():
        return float("nan")

    first = alpha_carbons[windows + 1] - alpha_carbons[windows]
    second = alpha_carbons[windows + 2] - alpha_carbons[windows + 1]
    third = alpha_carbons[windows + 3] - alpha_carbons[windows + 2]
    left = torch.cross(first, second, dim=-1)
    right = torch.cross(second, third, dim=-1)
    unit_second = second / second.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(second.dtype).eps)
    angles = torch.rad2deg(
        torch.atan2((torch.cross(left, right, dim=-1) * unit_second).sum(-1), (left * right).sum(-1))
    )

    low, high = HELICAL_DIHEDRAL_RANGE
    helical = angles[(angles.abs() > low) & (angles.abs() < high)]
    if not helical.numel():
        return float("nan")
    return (helical > 0).to(torch.float32).mean().item()


def report_geometry(coordinates: torch.Tensor, structures: StructureBatch) -> dict[str, float]:
    residues = coordinates.reshape(-1, 4, 3)
    mask = structures.node_mask
    mask = torch.ones_like(coordinates[:, 0], dtype=torch.bool) if mask is None else mask
    mask = mask.reshape(-1, 4)
    within = (residues[:, 1:] - residues[:, :-1]).norm(dim=-1)
    means = {
        name: within[:, index][mask[:, index] & mask[:, index + 1]].mean().item()
        for index, name in enumerate(("N-CA", "CA-C", "C-O"))
    }
    same_sample = structures.batch[4::4] == structures.batch[:-4:4]
    ca_distances = (residues[1:, 1] - residues[:-1, 1]).norm(dim=-1)
    means["CA-CA"] = ca_distances[same_sample & mask[1:, 1] & mask[:-1, 1]].mean().item()
    return means


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="a cath_backbone_diffusion checkpoint")
    parser.add_argument("--root", type=Path, required=True, help="directory holding the two chain-set files")
    parser.add_argument("--out", type=Path, default=Path("samples"))

    parser.add_argument("--chain", default=None, help="test-split chain name; default is the first")
    parser.add_argument("--samples", type=int, default=8, help="conformations to draw for that chain")

    parser.add_argument("--sampler", choices=["ddpm", "ddim"], default="ddpm",
                        help="ddpm is stochastic and walks every timestep; ddim is deterministic "
                             "given --seed and strides, and gives different geometry")
    parser.add_argument("--steps", type=int, default=50, help="DDIM grid size; ignored for ddpm")
    parser.add_argument("--start-t", type=int, default=None,
                        help="default is the largest timestep above --alpha-bar-floor")
    parser.add_argument("--alpha-bar-floor", type=float, default=1e-4)
    parser.add_argument("--clip-x0", type=float, default=3.0,
                        help="bound on the implied x0 in normalised units; 0 disables it")

    parser.add_argument("--weights", choices=["ema", "raw"], default="ema")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.sampler == "ddim" and args.steps < 2:
        parser.error("--steps must be at least 2 for DDIM")
    if not 0 < args.alpha_bar_floor <= 1:
        parser.error("--alpha-bar-floor must be in (0, 1]")
    if not math.isfinite(args.clip_x0) or args.clip_x0 < 0:
        parser.error("--clip-x0 must be finite and nonnegative")
    return args


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)
    model, pipeline, schedule, metadata = load_run(args.checkpoint, device, weights=args.weights)
    start_t = args.start_t
    if start_t is None:
        start_t = highest_usable_timestep(schedule, args.alpha_bar_floor)
    if not 0 <= start_t < schedule.alpha_bars.numel():
        raise ValueError("--start-t must be within the checkpoint schedule")
    sigma_data = metadata["sigma_data"]
    if not math.isfinite(sigma_data) or sigma_data <= 0:
        raise ValueError("Checkpoint sigma_data must be finite and positive")
    grid = timestep_grid(start_t, args.steps) if args.sampler == "ddim" else None
    structures, chain = template_batch(args.root, args.chain, args.samples, device)
    generator = torch.Generator().manual_seed(args.seed)
    initial = torch.randn(structures.pos.shape, dtype=structures.pos.dtype, generator=generator).to(device)
    denoise = clip_x0_prediction(model, schedule, args.clip_x0) if args.clip_x0 else model
    sampled = sample_backbone_coordinates(
        denoise, pipeline, structures, initial, schedule,
        start_t=start_t, sampler=args.sampler, timesteps=grid, generator=generator,
    )
    coordinates = (sampled * sigma_data).cpu()
    structures = structures.to("cpu")
    paths = write_samples(coordinates, structures, args.out, chain)
    steps = len(grid) if grid is not None else start_t + 1
    print(f"{chain}: wrote {len(paths)} PDBs to {args.out} ({args.sampler.upper()}, {steps} steps)")
    geometry = report_geometry(coordinates, structures)
    print("Mean distances (Å): " + ", ".join(f"{name} {value:.2f}" for name, value in geometry.items()))
    handedness = report_handedness(coordinates, structures)
    print(f"Right-handed CA dihedrals: {handedness:.1%} (native ~93%, reflection-invariant ~50%)")


if __name__ == "__main__":
    main()
