"""Train a backbone denoising diffusion model on the CATH chain set.

    uv run python examples/trainers/cath_backbone_diffusion.py --root data/cath4.2 --download

Fetches the chain set on the first run with --download, then trains a timestep-conditioned EGNN
to predict the noise added to backbone coordinates. Pass the checkpoint to a sampler afterwards.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from equimol.backbones import build as build_backbone
from equimol.data.cath import CATHBackbones, download_chain_set
from equimol.diffusion import cosine_beta_schedule
from equimol.models import BackboneDenoiser
from equimol.pipeline import DistanceRBF, GraphPipeline, KNNBuilder, ResidueTypeOneHot
from equimol.structure import StructureBatch
from equimol.tasks import BackboneDiffusionTask
from equimol.training import Trainer, TrainerConfig


def pick_device(requested: str) -> torch.device:
    """Resolve "auto" to CUDA, then MPS, then CPU."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def start_wandb(args: argparse.Namespace):
    """Open a Weights & Biases run seeded with the command line, and return it.

    wandb is imported here rather than at module scope so the script runs without it installed.
    The returned Run is passed around explicitly instead of using wandb's module-level globals,
    which keeps a failed run from silently logging into whatever run was opened last.
    """
    import wandb

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    return wandb.init(project=args.wandb_project, name=args.wandb_name, config=config)


def build_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    """Build the train and validation loaders, collating with StructureBatch.from_structures."""
    splits = [
        CATHBackbones(args.root, split, min_residues=args.min_residues, max_residues=args.max_residues)
        for split in ("train", "validation")
    ]
    # A short run, to prove the wiring before committing a GPU to it.
    datasets = [Subset(d, range(min(args.limit, len(d)))) if args.limit else d for d in splits]

    return tuple(
        DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
            collate_fn=StructureBatch.from_structures,
        )
        for dataset, shuffle in zip(datasets, (True, False))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="directory holding the two chain-set files")
    parser.add_argument("--download", action="store_true", help="fetch them first if they are not there")
    parser.add_argument("--checkpoint-path", type=Path, default=Path("checkpoints/cath_denoiser.pt"))

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--ema-decay", type=float, default=0.999,
                        help="0 disables EMA; validation otherwise scores the EMA copy, which "
                             "lags the live weights badly over a short run")

    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--time-dim", type=int, default=32)
    parser.add_argument("--knn", type=int, default=16)
    parser.add_argument("--cutoff", type=float, default=10.0)
    parser.add_argument("--num-basis", type=int, default=32)

    parser.add_argument("--min-residues", type=int, default=1)
    parser.add_argument("--max-residues", type=int, default=256,
                        help="longer chains dominate the step time; raise it once the loop is proven")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N chains of each split")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--wandb", action="store_true",
                        help="log metrics to Weights & Biases; needs the tracking extra and a login. "
                             "Set WANDB_MODE=offline to record locally and sync later")
    parser.add_argument("--wandb-project", default="equimol-cath")
    parser.add_argument("--wandb-name", default=None, help="run name; wandb invents one if omitted")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    run = start_wandb(args) if args.wandb else None
    if args.download:
        download_chain_set(args.root)
    loader, val_loader = build_loaders(args)
    print(f"{len(loader.dataset)} training chains, {len(val_loader.dataset)} validation, on {device}")

    pipeline = GraphPipeline(
        builder=KNNBuilder(k=args.knn),
        node_featurizers=[ResidueTypeOneHot()],
        edge_featurizers=[DistanceRBF(num_basis=args.num_basis, cutoff=args.cutoff)],
    ).to(device)

    backbone = build_backbone(
        "egnn",
        in_dim=pipeline.node_dim + args.time_dim,
        edge_dim=pipeline.edge_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    )
    model = BackboneDenoiser(backbone, time_dim=args.time_dim).to(device)
    task = BackboneDiffusionTask(pipeline, cosine_beta_schedule(args.timesteps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")

    def report(row: dict[str, float]) -> None:
        """Trainer calls this once per validation, after the checkpoints are written."""
        print(json.dumps({key: round(value, 5) for key, value in row.items()}))
        if run is not None:
            run.log(row, step=int(row["epoch"]))

    trainer = Trainer(
        model,
        task,
        optimizer,
        TrainerConfig(
            epochs=args.epochs,
            checkpoint_path=args.checkpoint_path,
            select_metric="denoise_mse",
            ema_decay=args.ema_decay or None,
        ),
        device=device,
        # Sampling must use the same coordinate scale and schedule length, and a mismatch yields
        # structures that look plausible at the wrong size.
        metadata={
            "sigma_data": task.sigma_data,
            "timesteps": args.timesteps,
            "time_dim": args.time_dim,
            "knn": args.knn,
            "cutoff": args.cutoff,
            "num_basis": args.num_basis,
        },
        on_validation=report,
    )

    try:
        result = trainer.fit(loader, val_loader)
        if run is not None:  # before finish(), which closes the run to further writes
            run.summary["best_denoise_mse"] = result.best_metric
            run.summary["best_epoch"] = result.best_epoch
    finally:
        if run is not None:
            run.finish()

    print(f"best denoise_mse {result.best_metric:.5f} at epoch {result.best_epoch}")
    print(f"checkpoint written to {args.checkpoint_path}")


if __name__ == "__main__":
    main()
