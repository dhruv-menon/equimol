"""Train a backbone denoising diffusion model on the CATH chain set.

    uv run python examples/trainers/cath_backbone_diffusion.py --root data/cath4.2 --download

Fetches the chain set on the first run with --download, then trains a timestep-conditioned EGNN
to predict the noise added to backbone coordinates. Pass the checkpoint to a sampler afterwards.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch
from e3nn.o3 import Irreps
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from equimol.backbones import available as backbone_names
from equimol.backbones import build as build_backbone
from equimol.backbones.nequip import (
    GATE_ACTIVATIONS,
    IRREPS_LAYOUTS,
    NODE_MIXINGS,
    RESIDUALS,
    LEGACY_OPTIONS,
    NORMALIZATIONS,
    RADIAL_INITS,
)
from equimol.data.cath import CATHBackbones, download_chain_set
from equimol.diffusion import cosine_beta_schedule, linear_beta_schedule
from equimol.diffusion.schedules import DiffusionSchedule
from equimol.models import BackboneDenoiser
from equimol.pipeline import (
    BackboneAtomOneHot,
    BackboneBondDistance,
    BondedFlag,
    DistanceRBF,
    GraphPipeline,
    KNNBuilder,
    ResidueTypeOneHot,
    SequenceSeparation,
)
from equimol.structure import StructureBatch
from equimol.tasks import BackboneDiffusionTask
from equimol.tasks.backbone_diffusion import SIGMA_DATA
from equimol.training import Trainer, TrainerConfig
from equimol.utils import banner


def pick_device(requested: str) -> torch.device:
    """Resolve "auto" to CUDA, then MPS, then CPU."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class EpochProgress:
    """A tqdm bar per epoch, standing in for the training loader.

    The Trainer owns the epoch loop and iterates the loader itself, so the bar is created here,
    on each __iter__, rather than wrapped around a single pass. ReportingTask feeds it the loss.
    """

    def __init__(self, loader: DataLoader, epochs: int) -> None:
        self.loader = loader
        self.epochs = epochs
        self.epoch = 0
        self.bar: tqdm | None = None
        self.total = 0.0
        self.steps = 0
        self.loss_totals: dict[str, torch.Tensor] = {}

    def __iter__(self):
        self.epoch += 1
        self.total, self.steps = 0.0, 0
        self.loss_totals.clear()
        self.bar = tqdm(self.loader, desc=f"epoch {self.epoch}/{self.epochs}", leave=False, unit="batch")
        return iter(self.bar)

    def __len__(self) -> int:
        return len(self.loader)

    @property
    def dataset(self):
        return self.loader.dataset

    def report_loss(self, value: float, metrics: dict[str, torch.Tensor] | None = None) -> None:
        """Show the epoch's running mean, which is steadier than the latest batch."""
        self.total += value
        self.steps += 1
        for name, metric in (metrics or {}).items():
            self.loss_totals[name] = self.loss_totals.get(name, 0) + metric.detach()
        if self.bar is not None:
            self.bar.set_postfix(loss=f"{self.total / self.steps:.4f}")


class ReportingTask:
    """Passes everything through to the task, copying each training loss into the bar."""

    def __init__(self, task, progress: EpochProgress) -> None:
        self.task = task
        self.progress = progress

    def loss(self, model, batch):
        if getattr(self.task, "bond_loss_weight", 0):
            value, metrics = self.task.loss_with_metrics(model, batch)
            self.progress.report_loss(value.detach().item(), metrics)
            return value
        value = self.task.loss(model, batch)
        self.progress.report_loss(value.detach().item())
        return value

    def evaluate(self, model, loader, device):
        return self.task.evaluate(model, loader=loader, device=device)

    def accumulated_losses(self, model, batches, device):
        total = 0.0
        metrics = {}
        for loss, components in self.task.accumulated_losses(model, batches, device):
            total += loss.detach()
            for name, value in components.items():
                metrics[name] = metrics.get(name, 0) + value.detach()
            yield loss, components
        self.progress.report_loss(total.item(), metrics)


def metrics_appender(path: Path):
    """Return a callback appending one CSV row per validation, header written from the first row.

    Re-opened per row rather than held open, so a run killed mid-epoch still leaves every
    completed epoch on disk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    def append(row: dict[str, float]) -> None:
        with path.open("a+", newline="", encoding="utf-8") as handle:
            handle.seek(0)
            header = next(csv.reader(handle), None)
            if header is not None and header != list(row):
                raise ValueError(f"Metrics columns differ from {path}. Use a new checkpoint path for this run.")
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if header is None:
                writer.writeheader()
            writer.writerow(row)

    return append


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


def schedule_spec(args: argparse.Namespace) -> dict:
    """What build_schedule constructs, as JSON: the family and its shape parameters.

    The shape parameters decide alpha_bar at every timestep, and the sampler's whole algebra is
    read off alpha_bar, so a schedule rebuilt from the wrong family or the wrong parameters
    samples happily and returns nonsense. ``timesteps`` stays a flat key of its own.
    """
    if args.schedule == "linear":
        return {"name": "linear", "params": {"beta_start": args.beta_start, "beta_end": args.beta_end}}
    return {"name": "cosine", "params": {"s": args.cosine_s, "max_beta": args.max_beta}}


def build_schedule(args: argparse.Namespace) -> DiffusionSchedule:
    """Build the beta schedule described by the schedule arguments."""
    if args.schedule == "linear":
        return linear_beta_schedule(args.timesteps, beta_start=args.beta_start, beta_end=args.beta_end)
    return cosine_beta_schedule(args.timesteps, s=args.cosine_s, max_beta=args.max_beta)


def pipeline_spec(args: argparse.Namespace) -> dict:
    """What build_pipeline constructs, as JSON: a class name and its arguments per component.

    Recorded in the checkpoint so a sampler can rebuild this exact graph. Swapping KNNBuilder
    for RadiusBuilder changes no feature width, so node_dim and edge_dim cannot reveal a
    mismatch; the names can.
    """
    edge_featurizers = [
        {"name": "DistanceRBF", "params": {"num_basis": args.num_basis, "cutoff": args.cutoff}},
        {"name": "SequenceSeparation", "params": {}},
        {"name": "BondedFlag", "params": {}},
    ]
    if getattr(args, "bond_distance_features", False):
        edge_featurizers.append({"name": "BackboneBondDistance", "params": {"angstroms_per_unit": SIGMA_DATA}})
    return {
        "builder": {"name": "KNNBuilder", "params": {"k": args.knn, "include_bonds": True}},
        "node_featurizers": [
            {"name": "ResidueTypeOneHot", "params": {}},
            {"name": "BackboneAtomOneHot", "params": {}},
        ],
        "edge_featurizers": edge_featurizers,
    }


def build_pipeline(args: argparse.Namespace) -> GraphPipeline:
    """Build the graph pipeline described by the graph arguments."""
    edge_featurizers = [DistanceRBF(num_basis=args.num_basis, cutoff=args.cutoff), SequenceSeparation(), BondedFlag()]
    if getattr(args, "bond_distance_features", False):
        edge_featurizers.append(BackboneBondDistance(angstroms_per_unit=SIGMA_DATA))
    return GraphPipeline(
        builder=KNNBuilder(k=args.knn, include_bonds=True),
        node_featurizers=[ResidueTypeOneHot(), BackboneAtomOneHot()],
        edge_featurizers=edge_featurizers,
    )


def build_denoiser(pipeline: GraphPipeline, args: argparse.Namespace) -> BackboneDenoiser:
    """Build the timestep-conditioned denoiser for ``pipeline``'s feature widths.

    The backbone reads ``pipeline.node_dim + args.time_dim`` node features, since
    BackboneDenoiser concatenates the timestep embedding onto h.
    """
    backbone_options = {}
    if args.backbone == "painn2":
        backbone_options["tensor_dim"] = args.tensor_dim
    if args.backbone == "nequip-e3":
        backbone_options["radial_init_gain"] = getattr(args, "radial_init_gain", 1.0)
        backbone_options["irreps_target"] = getattr(args, "irreps_target", None)
        backbone_options["radial_init"] = args.radial_init
        backbone_options["normalization"] = args.normalization
        backbone_options["gate_activation"] = args.gate_activation
        backbone_options["irreps_layout"] = args.irreps_layout
        backbone_options["residual"] = args.residual
        backbone_options["node_mixing"] = args.node_mixing
        backbone_options["residual_scale"] = args.residual_scale
    backbone = build_backbone(
        args.backbone,
        in_dim=pipeline.node_dim + args.time_dim,
        edge_dim=pipeline.edge_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        **backbone_options,
    )
    return BackboneDenoiser(backbone, time_dim=args.time_dim)


def checkpoint_metadata(
    args: argparse.Namespace,
    task: BackboneDiffusionTask,
    pipeline: GraphPipeline,
) -> dict[str, object]:
    """Everything a sampler needs to rebuild this run from the checkpoint alone.

    Enough to reconstruct the model and the graph it was trained on: ``build_denoiser`` and
    ``build_pipeline`` take their arguments from these keys, so a sampler can reproduce both
    without being told the command line. ``node_dim`` and ``edge_dim`` are recorded as well,
    so a loader can check the featurizers it rebuilt still produce the widths the weights
    expect rather than failing later on a shape mismatch.

    Sampling must also reproduce the coordinate scale and the schedule: a mismatch in
    ``sigma_data`` yields structures that look plausible at the wrong size, and a mismatch in
    ``timesteps`` or ``schedule`` puts every alpha_bar at the wrong value.

    ``pipeline`` names the builder and every featurizer with its arguments, so a sampler
    rebuilds the graph rather than assuming it. ``knn``, ``cutoff`` and ``num_basis`` stay as
    flat keys for anything already reading them.
    """
    return {
        "sigma_data": task.sigma_data,
        "timesteps": args.timesteps,
        "schedule": schedule_spec(args),
        "time_dim": args.time_dim,
        "knn": args.knn,
        "cutoff": args.cutoff,
        "num_basis": args.num_basis,
        "backbone": args.backbone,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "radial_init_gain": args.radial_init_gain,
        "irreps_target": args.irreps_target,
        "radial_init": args.radial_init,
        "normalization": args.normalization,
        "gate_activation": args.gate_activation,
        "irreps_layout": args.irreps_layout,
        "residual": args.residual,
        "node_mixing": args.node_mixing,
        "tensor_dim": args.tensor_dim,
        "residual_scale": args.residual_scale,
        "node_dim": pipeline.node_dim,
        "edge_dim": pipeline.edge_dim,
        "pipeline": pipeline_spec(args),
    }


def config_arguments(path: Path, parser: argparse.ArgumentParser) -> list[str]:
    """Convert a flat JSON config to CLI defaults so both use argparse validation."""
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        parser.error(f"could not read {path}: {exc}")
    if not isinstance(config, dict):
        parser.error(f"{path} must contain a JSON object")

    arguments = []
    for key, value in config.items():
        name = key.replace("_", "-")
        if name == "config" or not isinstance(value, (str, int, float, bool)):
            parser.error(f"invalid config entry {key!r} in {path}")
        if isinstance(value, bool):
            arguments.append(f"--{name}" if value else f"--no-{name}")
        else:
            arguments.append(f"--{name}={value}")
    return arguments


def main() -> None:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, help="JSON training settings; CLI flags override them")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, parents=[config_parser],
    )
    parser.add_argument("--root", type=Path, required=True, help="directory holding the two chain-set files")
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, help="fetch them first if they are not there")
    parser.add_argument("--checkpoint-path", type=Path, default=Path("checkpoints/cath_denoiser.pt"))
    parser.add_argument("--resume-from", type=Path, help="resume from a saved training checkpoint")

    parser.add_argument("--epochs", type=int, default=100, help="total epochs, including completed epochs")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation-steps", type=int, help="microbatches per optimizer update (default 1)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, help="max gradient norm; logs the pre-clip peak")
    parser.add_argument("--bond-loss-weight", type=float, default=0.0, help="0 disables the auxiliary loss")
    parser.add_argument("--bond-min-alpha-bar", type=float, default=0.25, help="minimum signal for bond supervision")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", choices=["cosine", "linear"], default="cosine")
    parser.add_argument("--cosine-s", type=float, default=0.008, help="cosine schedule offset")
    parser.add_argument("--max-beta", type=float, default=0.999, help="cosine schedule beta clamp")
    parser.add_argument("--beta-start", type=float, default=1e-4, help="linear schedule only")
    parser.add_argument("--beta-end", type=float, default=2e-2, help="linear schedule only")
    parser.add_argument("--ema-decay", type=float, default=0.999,
                        help="0 disables EMA; validation otherwise scores the EMA copy, which "
                             "lags the live weights badly over a short run")

    parser.add_argument("--backbone", default="egnn", choices=backbone_names(),
                        help="which registered backbone to train")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--irreps-target", type=Irreps, help="NequIP hidden irreps, including a 1o vector channel")
    parser.add_argument("--tensor-dim", type=int, default=None,
                        help="PaiNN2 rank-2 channel count; defaults to hidden_dim // 4")
    parser.add_argument("--radial-init-gain", type=float,
                        help="NequIP radial output gain at initialization; --radial-init legacy only")
    parser.add_argument("--radial-init", choices=RADIAL_INITS, default="legacy",
                        help="NequIP radial weight scaling; 'forward' is scale-correct but trains worse")
    parser.add_argument("--normalization", choices=NORMALIZATIONS, default="none",
                        help="NequIP equivariant normalisation on the gate input; costs accuracy so far")
    parser.add_argument("--gate-activation", choices=sorted(GATE_ACTIVATIONS), default="sigmoid",
                        help="NequIP gating nonlinearity; official NequIP uses silu")
    parser.add_argument("--irreps-layout", choices=IRREPS_LAYOUTS, default="sorted",
                        help="NequIP intermediate irrep order; 'unsorted' reproduces pre-correction runs")
    parser.add_argument("--residual", choices=RESIDUALS, default="none",
                        help="NequIP identity path around each interaction after the first")
    parser.add_argument("--node-mixing", choices=NODE_MIXINGS, default="none",
                        help="NequIP on-node invariant contractions of l > 0 features")
    parser.add_argument("--residual-scale", type=float, default=1.0,
                        help="NequIP constant on both residual updates; 1/sqrt(num_layers) "
                             "holds accumulated variance at one block's scale")
    parser.add_argument("--time-dim", type=int, default=32)
    parser.add_argument("--knn", type=int, default=16)
    parser.add_argument("--cutoff", type=float, default=1.25, help="RBF cutoff in normalized coordinate units")
    parser.add_argument("--num-basis", type=int, default=32)
    parser.add_argument("--bond-distance-features", action=argparse.BooleanOptionalAction,
                        help="add bond type and log distance ratio")

    parser.add_argument("--min-residues", type=int, default=1)
    parser.add_argument("--max-residues", type=int, default=256,
                        help="longer chains dominate the step time; raise it once the loop is proven")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N chains of each split")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)

    cli = sys.argv[1:]
    config_path = config_parser.parse_known_args(cli)[0].config
    defaults = config_arguments(config_path, parser) if config_path is not None else []
    args = parser.parse_args([*defaults, *cli])
    if args.accumulation_steps is not None and args.accumulation_steps < 1:
        parser.error("--accumulation-steps must be positive")
    if args.grad_clip is not None and (not math.isfinite(args.grad_clip) or args.grad_clip <= 0):
        parser.error("--grad-clip must be finite and positive")
    if not math.isfinite(args.bond_loss_weight) or args.bond_loss_weight < 0:
        parser.error("--bond-loss-weight must be finite and non-negative")
    if not math.isfinite(args.residual_scale) or args.residual_scale <= 0:
        parser.error("--residual-scale must be finite and positive")
    if not 0 < args.bond_min_alpha_bar <= 1:
        parser.error("--bond-min-alpha-bar must be in (0, 1]")
    if args.tensor_dim is not None and args.backbone != "painn2":
        parser.error("--tensor-dim requires --backbone painn2")
    if args.backbone == "painn2":
        # Resolve it here rather than leaving None in the metadata: a checkpoint has to
        # name the width it was trained at, not defer to whatever the default is later.
        if args.tensor_dim is None:
            args.tensor_dim = max(1, args.hidden_dim // 4)
        if args.tensor_dim < 1:
            parser.error("--tensor-dim must be positive")
    if args.irreps_target is not None:
        if args.backbone != "nequip-e3":
            parser.error("--irreps-target requires --backbone nequip-e3")
        if not args.irreps_target.count("1o"):
            parser.error("--irreps-target must include at least one 1o vector channel")
        args.irreps_target = str(args.irreps_target.simplify())
    if args.radial_init_gain is not None:
        if args.backbone != "nequip-e3":
            parser.error("--radial-init-gain requires --backbone nequip-e3")
        if not math.isfinite(args.radial_init_gain) or args.radial_init_gain <= 0:
            parser.error("--radial-init-gain must be finite and positive")
        if args.radial_init != "legacy":
            parser.error("--radial-init-gain requires --radial-init legacy")
    for flag, value, default in (
        ("--radial-init", args.radial_init, "legacy"),
        ("--normalization", args.normalization, "none"),
        ("--gate-activation", args.gate_activation, "sigmoid"),
        ("--irreps-layout", args.irreps_layout, "sorted"),
        ("--residual", args.residual, "none"),
        ("--node-mixing", args.node_mixing, "none"),
        ("--residual-scale", args.residual_scale, 1.0),
    ):
        if value != default and args.backbone != "nequip-e3":
            parser.error(f"{flag} requires --backbone nequip-e3")

    start_epoch = 0
    saved_gain = 1.0
    saved_accumulation_steps = 1
    if args.resume_from is not None:
        if not args.resume_from.is_file():
            parser.error(f"checkpoint not found at {args.resume_from}")
        checkpoint = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        start_epoch = checkpoint["epoch"]
        metadata = checkpoint.get("metadata", {})
        saved_gain = metadata.get("radial_init_gain", 1.0)
        saved_irreps = metadata.get("irreps_target")
        saved_accumulation_steps = checkpoint.get("config", {}).get("accumulation_steps", 1)
        del checkpoint
        if args.epochs <= start_epoch:
            parser.error(f"--epochs must exceed the checkpoint epoch ({start_epoch})")
        if args.radial_init_gain is not None and args.radial_init_gain != saved_gain:
            parser.error("--radial-init-gain can only be changed for a fresh run")
        if args.irreps_target is not None and args.irreps_target != saved_irreps:
            parser.error("--irreps-target can only be changed for a fresh run")
        args.irreps_target = saved_irreps
        saved_tensor_dim = metadata.get("tensor_dim")
        if saved_tensor_dim is not None:
            if args.tensor_dim != saved_tensor_dim:
                parser.error("--tensor-dim can only be changed for a fresh run")
            args.tensor_dim = saved_tensor_dim
        # A checkpoint from before the radial and normalisation correction records none
        # of these, and its weights match the architecture they default to. Resuming
        # must rebuild that architecture, not silently train a different one.
        for option, legacy in LEGACY_OPTIONS.items():
            saved = metadata.get(option, legacy)
            if getattr(args, option) != saved and parser.get_default(option) != getattr(args, option):
                parser.error(f"--{option.replace('_', '-')} can only be changed for a fresh run")
            setattr(args, option, saved)
    if args.radial_init_gain is None:
        args.radial_init_gain = saved_gain
    if args.accumulation_steps is None:
        args.accumulation_steps = saved_accumulation_steps

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    run_path = args.checkpoint_path.with_suffix(".run.json")
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_config = {
        **vars(args),
        "config": str(config_path) if config_path is not None else None,
        "root": str(args.root),
        "checkpoint_path": str(args.checkpoint_path),
        "resume_from": str(args.resume_from) if args.resume_from is not None else None,
        "device": str(device),
    }
    run = {"config": run_config, "results": None}

    def write_run() -> None:
        temporary = run_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(run_path)

    write_run()
    # Before the download and the data, so a run that dies on either still says what it was.
    print(banner(f"backbone diffusion on CATH · {device}", f"root {args.root}"))

    if args.download:
        download_chain_set(args.root)
    loader, val_loader = build_loaders(args)
    print(f"{len(loader.dataset)} training chains, {len(val_loader.dataset)} validation, on {device}")

    pipeline = build_pipeline(args).to(device)
    model = build_denoiser(pipeline, args).to(device)
    task = BackboneDiffusionTask(
        pipeline,
        build_schedule(args),
        bond_loss_weight=args.bond_loss_weight,
        bond_min_alpha_bar=args.bond_min_alpha_bar,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")

    progress = EpochProgress(loader, args.epochs)
    progress.epoch = start_epoch
    metrics_path = args.checkpoint_path.with_suffix(".metrics.csv")
    append_metrics = metrics_appender(metrics_path)

    def report(row: dict[str, float]) -> None:
        """Trainer calls this once per validation, after the checkpoints are written."""
        row = {**row, **{name: total.item() / progress.steps for name, total in progress.loss_totals.items()}}
        tqdm.write(" ".join(
            f"{key}={value:.5f}" if isinstance(value, float) else f"{key}={value}"
            for key, value in row.items()
        ))
        append_metrics(row)

    trainer = Trainer(
        model,
        ReportingTask(task, progress),
        optimizer,
        TrainerConfig(
            epochs=args.epochs,
            checkpoint_path=args.checkpoint_path,
            select_metric="denoise_mse",
            grad_clip=args.grad_clip,
            ema_decay=args.ema_decay or None,
            accumulation_steps=args.accumulation_steps,
        ),
        device=device,
        metadata=checkpoint_metadata(args, task, pipeline),
        on_validation=report,
    )

    result = trainer.fit(progress, val_loader, resume_from=args.resume_from)

    best_row = next((row for row in result.history if row["epoch"] == result.best_epoch), {})
    run["results"] = {
        "best_epoch": result.best_epoch or None,
        "validation_metrics": {
            name: value if math.isfinite(value) else None
            for name, value in best_row.items()
            if name not in ("epoch", "wall_time") and not name.startswith("train_")
        },
        "wall_time_seconds": result.wall_time,
        "artifacts": {
            "best_checkpoint": trainer.best.name if result.best_epoch and trainer.best.is_file() else None,
            "last_checkpoint": trainer.last.name,
            "metrics_csv": metrics_path.name,
        },
    }
    write_run()

    print(f"best denoise_mse {result.best_metric:.5f} at epoch {result.best_epoch}")
    print(f"checkpoint {args.checkpoint_path}, metrics {metrics_path}, run {run_path}")


if __name__ == "__main__":
    main()
