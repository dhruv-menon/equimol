"""Tests for examples/trainers/cath_backbone_diffusion.py, the CATH training entry point.

The script is the only place the whole path is wired together — dataset, collate, pipeline,
denoiser, task, Trainer — so these tests check the wiring rather than the science.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from equimol.data.cath import CHAIN_SET, CHAIN_SET_SPLITS
from equimol.io import load_pdb
from equimol.diffusion import cosine_beta_schedule, linear_beta_schedule
from equimol.pipeline import (
    BackboneAtomOneHot,
    BondedFlag,
    DistanceRBF,
    GraphPipeline,
    KNNBuilder,
    RadiusBuilder,
    ResidueTypeOneHot,
    SequenceSeparation,
)
from equimol.structure import BACKBONE_ATOMS, RESIDUE_TYPES, StructureBatch
from equimol.utils.banner import ART

pytestmark = pytest.mark.training

_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "trainers" / "cath_backbone_diffusion.py"
_SPEC = importlib.util.spec_from_file_location("cath_backbone_diffusion_example", _SCRIPT)
trainer = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(trainer)

_SAMPLER_SCRIPT = _SCRIPT.parents[1] / "samplers" / "cath_backbone_sample.py"
_SAMPLER_SPEC = importlib.util.spec_from_file_location("cath_backbone_sample_example", _SAMPLER_SCRIPT)
sampler_module = importlib.util.module_from_spec(_SAMPLER_SPEC)
assert _SAMPLER_SPEC.loader is not None
_SAMPLER_SPEC.loader.exec_module(sampler_module)

LETTERS = "ARNDCQEGHILKMFPSTWYV"


def _chain(name: str, residues: int) -> dict:
    """A crude helix, so neighbour distances are protein-like rather than random."""
    coords: dict[str, list] = {atom: [] for atom in ("N", "CA", "C", "O")}
    for r in range(residues):
        angle = r * 1.75
        base = (1.6 * math.cos(angle), 1.6 * math.sin(angle), 1.5 * r)
        for k, atom in enumerate(("N", "CA", "C", "O")):
            coords[atom].append([base[0] + 0.6 * k, base[1] + 0.3 * k, base[2] + 0.35 * k])
    coords["O"][1] = [float("nan")] * 3  # one unresolved atom, as the real corpus has
    return {"name": name, "seq": LETTERS[:residues] * (residues // 20 + 1), "coords": coords}


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    records = [_chain(f"ch{i}", 8 + i) for i in range(6)]
    for record in records:
        record["seq"] = record["seq"][: len(record["coords"]["N"])]
    (tmp_path / CHAIN_SET).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    names = [r["name"] for r in records]
    (tmp_path / CHAIN_SET_SPLITS).write_text(
        json.dumps({"train": names[:4], "validation": names[4:], "test": []}), encoding="utf-8"
    )
    return tmp_path


def _args(corpus: Path, tmp_path: Path, **overrides) -> argparse.Namespace:
    settings = dict(
        root=corpus,
        download=False,
        checkpoint_path=tmp_path / "ckpt.pt",
        epochs=1,
        batch_size=2,
        lr=1e-3,
        timesteps=20,
        schedule="cosine",
        cosine_s=0.008,
        max_beta=0.999,
        beta_start=1e-4,
        beta_end=2e-2,
        ema_decay=0.0,
        hidden_dim=16,
        num_layers=1,
        time_dim=8,
        knn=4,
        cutoff=1.25,
        num_basis=4,
        min_residues=1,
        max_residues=None,
        limit=None,
        num_workers=0,
        device="cpu",
        seed=0,
    )
    settings.update(overrides)
    return argparse.Namespace(**settings)


def _argv(corpus: Path, tmp_path: Path, *extra: str) -> list[str]:
    return [
        "cath_backbone_diffusion.py",
        "--root", str(corpus),
        "--checkpoint-path", str(tmp_path / "ckpt.pt"),
        "--epochs", "1", "--batch-size", "2", "--timesteps", "20",
        "--hidden-dim", "16", "--num-layers", "1", "--time-dim", "8", "--knn", "4",
        "--num-basis", "4", "--ema-decay", "0", "--device", "cpu",
        *extra,
    ]


def test_the_loaders_yield_structure_batches(corpus, tmp_path):
    """The collate function has to be StructureBatch.from_structures, or the task cannot read it."""
    loader, val_loader = trainer.build_loaders(_args(corpus, tmp_path))

    batch = next(iter(loader))
    assert isinstance(batch, StructureBatch)
    assert batch.num_structures == 2
    assert batch.node_mask is not None
    assert batch.pos.shape[0] % 4 == 0
    assert len(loader.dataset) == 4 and len(val_loader.dataset) == 2


def test_limit_shortens_both_splits(corpus, tmp_path):
    loader, val_loader = trainer.build_loaders(_args(corpus, tmp_path, limit=1))

    assert len(loader.dataset) == 1
    assert len(val_loader.dataset) == 1


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
])
def test_pipeline_keeps_backbone_topology_under_coordinate_corruption(corpus, tmp_path, device):
    args = _args(corpus, tmp_path, knn=1)
    _, val_loader = trainer.build_loaders(args)
    structures = next(iter(val_loader)).to(device)
    noisy = torch.zeros_like(structures.pos)
    noisy[:, 0] = 10 * torch.arange(len(noisy), device=device)
    noisy[4, 0] = 30.1
    graph = trainer.build_pipeline(args).to(device)(structures.with_pos(noisy))
    edges = list(map(tuple, graph.edge_index.T.tolist()))
    bonds = set(map(tuple, structures.bond_index.T.tolist()))
    assert len(edges) == len(set(edges))
    assert bonds <= set(edges)
    assert structures.node_mask[graph.edge_index].all()
    assert (graph.batch[graph.edge_index[0]] == graph.batch[graph.edge_index[1]]).all()
    spotlight = graph.edge_attr[edges.index((2, 4))].cpu()
    torch.testing.assert_close(spotlight[:args.num_basis], torch.zeros(args.num_basis))
    torch.testing.assert_close(spotlight[-3:], torch.tensor([math.log(2), 0.0, 1.0]))
    assert graph.edge_attr[edges.index((3, 4)), -1] == 0
    assert {edge for edge, flag in zip(edges, graph.edge_attr[:, -1]) if flag} == bonds
    torch.testing.assert_close(graph.h[:4, len(RESIDUE_TYPES):].cpu(), torch.eye(4))


def test_limit_does_not_overrun_a_short_split(corpus, tmp_path):
    loader, val_loader = trainer.build_loaders(_args(corpus, tmp_path, limit=99))

    assert len(loader.dataset) == 4 and len(val_loader.dataset) == 2


def test_only_the_training_loader_shuffles(corpus, tmp_path):
    """Shuffled training, fixed validation order; the metric should not move for ordering reasons."""
    loader, val_loader = trainer.build_loaders(_args(corpus, tmp_path))

    assert isinstance(loader.sampler, torch.utils.data.RandomSampler)
    assert isinstance(val_loader.sampler, torch.utils.data.SequentialSampler)


@pytest.mark.parametrize("name", ["cpu", "meta"])
def test_pick_device_honours_an_explicit_choice(name):
    assert trainer.pick_device(name) == torch.device(name)


def test_pick_device_auto_lands_somewhere_real():
    device = trainer.pick_device("auto")

    assert device.type in {"cuda", "mps", "cpu"}
    torch.zeros(1, device=device)  # the choice has to be usable, not just named


def test_training_runs_and_records_the_scale_in_the_checkpoint(corpus, tmp_path, monkeypatch, capsys):
    """sigma_data and the schedule length must reach the checkpoint: sampling needs both."""
    monkeypatch.setattr("sys.argv", [
        "cath_backbone_diffusion.py",
        "--root", str(corpus),
        "--checkpoint-path", str(tmp_path / "ckpt.pt"),
        "--epochs", "1", "--batch-size", "2", "--timesteps", "20",
        "--hidden-dim", "16", "--num-layers", "1", "--time-dim", "8", "--knn", "4",
        "--num-basis", "4", "--ema-decay", "0", "--device", "cpu",
    ])

    trainer.main()

    checkpoint = torch.load(tmp_path / "ckpt.pt", weights_only=False)
    metadata = checkpoint["metadata"]
    assert metadata["sigma_data"] == pytest.approx(9.14)
    assert metadata["timesteps"] == 20
    assert metadata["schedule"] == {"name": "cosine", "params": {"s": 0.008, "max_beta": 0.999}}
    assert metadata["time_dim"] == 8
    assert (metadata["knn"], metadata["cutoff"], metadata["num_basis"]) == (4, 1.25, 4)
    assert (metadata["backbone"], metadata["hidden_dim"], metadata["num_layers"]) == ("egnn", 16, 1)
    assert (metadata["node_dim"], metadata["edge_dim"]) == (len(RESIDUE_TYPES) + len(BACKBONE_ATOMS), 7)
    assert metadata["pipeline"] == {
        "builder": {"name": "KNNBuilder", "params": {"k": 4, "include_bonds": True}},
        "node_featurizers": [
            {"name": "ResidueTypeOneHot", "params": {}},
            {"name": "BackboneAtomOneHot", "params": {}},
        ],
        "edge_featurizers": [
            {"name": "DistanceRBF", "params": {"num_basis": 4, "cutoff": 1.25}},
            {"name": "SequenceSeparation", "params": {}},
            {"name": "BondedFlag", "params": {}},
        ],
    }
    assert checkpoint["select_metric"] == "denoise_mse"
    assert math.isfinite(checkpoint["best_metric"])
    assert "denoise_mse" in capsys.readouterr().out


def test_the_checkpoint_metadata_is_enough_to_rebuild_the_model(corpus, tmp_path, monkeypatch):
    """A sampler gets the checkpoint and nothing else, so the metadata must stand on its own.

    Rebuilds the pipeline and the denoiser from the recorded keys alone -- no command line, no
    inferring widths from the weights -- and loads the state dict with strict=True, which fails
    on any missing, unexpected or mis-shaped parameter.
    """
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path))
    trainer.main()
    checkpoint = torch.load(tmp_path / "ckpt.pt", weights_only=False)
    metadata = checkpoint["metadata"]

    rebuilt_args = argparse.Namespace(
        knn=metadata["knn"], num_basis=metadata["num_basis"], cutoff=metadata["cutoff"],
        backbone=metadata["backbone"], hidden_dim=metadata["hidden_dim"],
        num_layers=metadata["num_layers"], time_dim=metadata["time_dim"],
    )
    pipeline = trainer.build_pipeline(rebuilt_args)
    assert (pipeline.node_dim, pipeline.edge_dim) == (metadata["node_dim"], metadata["edge_dim"])

    model = trainer.build_denoiser(pipeline, rebuilt_args)
    model.load_state_dict(checkpoint["model"], strict=True)


@pytest.mark.parametrize("sampler, legacy, backbone", [
    ("ddim", False, "egnn"), ("ddpm", True, "egnn"), ("ddim", False, "painn"),
    ("ddim", False, "nequip-e3"),
])
def test_sampler_cli_writes_backbones_from_training_checkpoint(corpus, tmp_path, monkeypatch, sampler, legacy, backbone):
    splits_path = corpus / CHAIN_SET_SPLITS
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    splits["test"] = ["held_out"]
    splits_path.write_text(json.dumps(splits), encoding="utf-8")
    with (corpus / CHAIN_SET).open("a", encoding="utf-8") as records:
        records.write(json.dumps(_chain("held_out", 8)) + "\n")
    if legacy:
        def legacy_pipeline(args):
            return GraphPipeline(
                KNNBuilder(args.knn), [ResidueTypeOneHot()],
                [DistanceRBF(num_basis=args.num_basis, cutoff=args.cutoff)],
            )

        monkeypatch.setattr(trainer, "build_pipeline", legacy_pipeline)
    schedule = "cosine" if legacy else "linear"
    feature_flags = [] if legacy else ["--bond-distance-features"]
    target = None
    if backbone == "nequip-e3":
        target = "16x0e+16x1o+2x2e"
        feature_flags += ["--radial-init", "legacy", "--radial-init-gain", "3.0", "--irreps-target", target]
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path, "--schedule", schedule, "--backbone", backbone, *feature_flags))
    trainer.main()
    checkpoint_path = tmp_path / "ckpt.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if legacy:
        keys = ("sigma_data", "timesteps", "time_dim", "knn", "cutoff", "num_basis")
        checkpoint["metadata"] = {key: checkpoint["metadata"][key] for key in keys}
        torch.save(checkpoint, checkpoint_path)
    else:
        metadata = checkpoint["metadata"]
        assert metadata["backbone"] == backbone
        assert metadata["radial_init_gain"] == (3.0 if backbone == "nequip-e3" else 1.0)
        assert metadata["irreps_target"] == target
        if target is not None:
            assert checkpoint["model"]["vector_readout.weight"].shape == (1, 16)
        assert metadata["pipeline"]["edge_featurizers"][-1] == {
            "name": "BackboneBondDistance", "params": {"angstroms_per_unit": metadata["sigma_data"]},
        }
        assert metadata["edge_dim"] == 12

    script = _SCRIPT.parents[1] / "samplers" / "cath_backbone_sample.py"
    out = tmp_path / "samples"
    result = subprocess.run(
        [sys.executable, str(script), "--checkpoint", str(checkpoint_path), "--root", str(corpus),
         "--chain", "held_out", "--out", str(out), "--sampler", sampler, "--samples", "2",
         "--start-t", "3", "--steps", "2", "--device", "cpu"],
        capture_output=True, text=True, check=True,
    )
    calls = 4 if sampler == "ddpm" else 2
    assert f"{sampler.upper()}, {calls} steps" in result.stdout
    paths = sorted(out.glob("*.pdb"))
    assert [path.name for path in paths] == ["held_out_000.pdb", "held_out_001.pdb"]
    backbones = [load_pdb(path) for path in paths]
    for backbone in backbones:
        assert backbone.pos.shape == (31, 3)
        assert torch.isfinite(backbone.pos).all()
        assert backbone.residue_type[0] == RESIDUE_TYPES.index("ALA")
    assert not torch.equal(backbones[0].pos, backbones[1].pos)


def test_run_manifest_records_resolved_config_and_best_validation(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path, "--epochs", "2", "--seed", "17"))
    trainer.main()

    run = json.loads((tmp_path / "ckpt.run.json").read_text(encoding="utf-8"))
    assert run["config"]["root"] == str(corpus)
    assert run["config"]["seed"] == 17
    assert run["config"]["epochs"] == 2
    assert run["config"]["device"] == "cpu"
    assert run["config"]["hidden_dim"] == 16
    checkpoint = torch.load(tmp_path / "ckpt.last.pt", map_location="cpu", weights_only=True)
    results = run["results"]
    assert results["best_epoch"] == checkpoint["best_epoch"]
    assert results["wall_time_seconds"] >= checkpoint["wall_time"] > 0
    best_row = next(row for row in checkpoint["history"] if row["epoch"] == results["best_epoch"])
    assert set(results["validation_metrics"]) == {"denoise_mse", "denoise_mse_low_t", "denoise_mse_high_t"}
    for name, value in results["validation_metrics"].items():
        expected = best_row[name]
        assert value == (expected if math.isfinite(expected) else None)
    assert results["artifacts"] == {
        "best_checkpoint": "ckpt.pt", "last_checkpoint": "ckpt.last.pt", "metrics_csv": "ckpt.metrics.csv",
    }
    assert all((tmp_path / name).is_file() for name in results["artifacts"].values())


def test_run_manifest_records_config_before_loading_data(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path))

    def unavailable(args):
        raise RuntimeError("data unavailable")

    monkeypatch.setattr(trainer, "build_loaders", unavailable)
    with pytest.raises(RuntimeError, match="data unavailable"):
        trainer.main()

    run = json.loads((tmp_path / "ckpt.run.json").read_text(encoding="utf-8"))
    assert run["config"]["batch_size"] == 2
    assert run["results"] is None


def test_json_config_and_cli_overrides_train_with_accumulation(corpus, tmp_path, monkeypatch):
    config = tmp_path / "training.json"
    config.write_text(json.dumps({
        "root": str(corpus), "checkpoint_path": str(tmp_path / "ckpt.pt"), "device": "cpu",
        "epochs": 2, "batch_size": 1, "accumulation_steps": 2, "hidden_dim": 16, "num_layers": 1,
        "timesteps": 20, "bond_loss_weight": 0.05, "bond_distance_features": True,
    }), encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        "cath_backbone_diffusion.py", "--config", str(config), "--epochs", "1",
        "--accumulation-steps", "3", "--no-bond-distance-features",
    ])
    trainer.main()

    run = json.loads((tmp_path / "ckpt.run.json").read_text(encoding="utf-8"))["config"]
    assert run["epochs"] == 1 and run["batch_size"] == 1 and run["accumulation_steps"] == 3
    assert run["config"] == str(config) and not run["bond_distance_features"]
    checkpoint = torch.load(tmp_path / "ckpt.last.pt", map_location="cpu", weights_only=True)
    assert checkpoint["config"]["accumulation_steps"] == 3
    assert max(state["step"].item() for state in checkpoint["optimizer"]["state"].values()) == 2
    with (tmp_path / "ckpt.metrics.csv").open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert float(row["train_loss"]) == pytest.approx(
        float(row["train_noise_mse"]) + 0.05 * float(row["train_bond_loss"]),
    )


@pytest.mark.parametrize("backbone, gain", [("painn", 1.0), ("nequip-e3", 3.0)])
def test_cli_resumes_from_last_checkpoint(corpus, tmp_path, monkeypatch, capsys, backbone, gain):
    argv = _argv(corpus, tmp_path, "--backbone", backbone, "--grad-clip", "1.0", "--bond-loss-weight", "0.05")
    target = "16x0e+16x1o+2x2e" if backbone == "nequip-e3" else None
    accumulation_steps = 2 if target is not None else 1
    nequip_args = (
        ["--radial-init", "legacy", "--radial-init-gain", str(gain), "--irreps-target", target]
        if target is not None else []
    )
    monkeypatch.setattr("sys.argv", [*argv, *nequip_args, "--accumulation-steps", str(accumulation_steps)])
    trainer.main()
    capsys.readouterr()

    last_path = tmp_path / "ckpt.last.pt"
    first = torch.load(last_path, map_location="cpu", weights_only=True)
    monkeypatch.setattr("sys.argv", [*argv, "--resume-from", str(last_path), "--epochs", "2"])
    trainer.main()

    resumed = torch.load(last_path, map_location="cpu", weights_only=True)
    assert resumed["epoch"] == 2
    assert resumed["history"][0] == first["history"][0]
    assert max(state["step"].item() for state in resumed["optimizer"]["state"].values()) == 4 // accumulation_steps
    assert "epoch 2/2" in capsys.readouterr().err
    with (tmp_path / "ckpt.metrics.csv").open(newline="", encoding="utf-8") as handle:
        assert [row["epoch"] for row in csv.DictReader(handle)] == ["1", "2"]
    run = json.loads((tmp_path / "ckpt.run.json").read_text(encoding="utf-8"))
    assert run["config"]["resume_from"] == str(last_path)
    assert run["config"]["radial_init_gain"] == resumed["metadata"]["radial_init_gain"] == gain
    assert run["config"]["irreps_target"] == resumed["metadata"]["irreps_target"] == target
    assert run["config"]["accumulation_steps"] == resumed["config"]["accumulation_steps"] == accumulation_steps


def test_the_recorded_graph_settings_are_the_ones_that_were_used(corpus, tmp_path, monkeypatch):
    """The metadata must follow the run, not the defaults: a stale key is worse than none."""
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path, "--knn", "3", "--num-basis", "6",
                                          "--cutoff", "7.5", "--hidden-dim", "8"))
    trainer.main()
    metadata = torch.load(tmp_path / "ckpt.pt", weights_only=False)["metadata"]

    assert (metadata["knn"], metadata["num_basis"]) == (3, 6)
    assert metadata["cutoff"] == pytest.approx(7.5)
    assert (metadata["hidden_dim"], metadata["edge_dim"]) == (8, 9)
    assert metadata["pipeline"]["builder"]["params"] == {"k": 3, "include_bonds": True}
    assert metadata["pipeline"]["edge_featurizers"][0]["params"] == {"num_basis": 6, "cutoff": 7.5}


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], {"name": "cosine", "params": {"s": 0.008, "max_beta": 0.999}}),
        (["--cosine-s", "0.02", "--max-beta", "0.95"],
         {"name": "cosine", "params": {"s": 0.02, "max_beta": 0.95}}),
        (["--schedule", "linear"],
         {"name": "linear", "params": {"beta_start": 1e-4, "beta_end": 2e-2}}),
        (["--schedule", "linear", "--beta-start", "5e-4", "--beta-end", "0.05"],
         {"name": "linear", "params": {"beta_start": 5e-4, "beta_end": 0.05}}),
    ],
)
def test_the_schedule_spec_rebuilds_the_schedule_that_was_trained(corpus, tmp_path, monkeypatch, flags, expected):
    """alpha_bar is what the sampler reads its algebra off, so the spec must pin it exactly.

    cosine and linear reach wildly different alpha_bar at the same timesteps, and neither one
    errors when rebuilt in place of the other, so compare the tensors rather than the names.
    """
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path, *flags))
    trainer.main()
    metadata = torch.load(tmp_path / "ckpt.pt", weights_only=False)["metadata"]

    assert metadata["schedule"] == expected
    spec = metadata["schedule"]
    factory = {"cosine": cosine_beta_schedule, "linear": linear_beta_schedule}[spec["name"]]
    rebuilt = factory(metadata["timesteps"], **spec["params"])
    trained = trainer.build_schedule(_args(corpus, tmp_path, **{
        "schedule": spec["name"],
        "cosine_s": spec["params"].get("s", 0.008),
        "max_beta": spec["params"].get("max_beta", 0.999),
        "beta_start": spec["params"].get("beta_start", 1e-4),
        "beta_end": spec["params"].get("beta_end", 2e-2),
    }))
    for field in ("betas", "alphas", "alpha_bars"):
        torch.testing.assert_close(getattr(rebuilt, field), getattr(trained, field))


def test_the_pipeline_spec_names_what_build_pipeline_builds(corpus, tmp_path):
    """The spec is written by hand beside build_pipeline, so pin that the two agree.

    Rebuilds each named component with its recorded arguments and compares against the pipeline
    the trainer would construct: a component renamed or an argument dropped on one side only
    shows up here rather than in a sampler, months later.
    """
    args = _args(corpus, tmp_path, knn=5, num_basis=7, cutoff=8.5)
    built = trainer.build_pipeline(args)
    spec = trainer.pipeline_spec(args)
    classes = {
        "BackboneAtomOneHot": BackboneAtomOneHot, "BondedFlag": BondedFlag,
        "KNNBuilder": KNNBuilder, "RadiusBuilder": RadiusBuilder,
        "ResidueTypeOneHot": ResidueTypeOneHot, "SequenceSeparation": SequenceSeparation,
        "DistanceRBF": DistanceRBF,
    }
    rebuild = lambda entry: classes[entry["name"]](**entry["params"])

    assert type(rebuild(spec["builder"])) is type(built.builder)
    assert rebuild(spec["builder"]).k == built.builder.k
    assert rebuild(spec["builder"]).include_bonds == built.builder.include_bonds
    assert [e["name"] for e in spec["node_featurizers"]] == [type(f).__name__ for f in built.node_featurizers]
    assert [e["name"] for e in spec["edge_featurizers"]] == [type(f).__name__ for f in built.edge_featurizers]

    rebuilt = GraphPipeline(
        builder=rebuild(spec["builder"]),
        node_featurizers=[rebuild(e) for e in spec["node_featurizers"]],
        edge_featurizers=[rebuild(e) for e in spec["edge_featurizers"]],
    )
    assert (rebuilt.node_dim, rebuilt.edge_dim) == (built.node_dim, built.edge_dim)


def test_download_is_not_attempted_without_the_flag(corpus, tmp_path, monkeypatch):
    """A present corpus must never trigger a 490 MB fetch."""
    def explode(*args, **kwargs):
        raise AssertionError("download_chain_set was called without --download")

    monkeypatch.setattr(trainer, "download_chain_set", explode)
    monkeypatch.setattr("sys.argv", [
        "cath_backbone_diffusion.py",
        "--root", str(corpus),
        "--checkpoint-path", str(tmp_path / "ckpt.pt"),
        "--epochs", "1", "--batch-size", "2", "--timesteps", "20",
        "--hidden-dim", "16", "--num-layers", "1", "--time-dim", "8", "--knn", "4",
        "--num-basis", "4", "--ema-decay", "0", "--device", "cpu",
    ])

    trainer.main()


# ----- banner, metrics file, progress bar ---------------------------------------------------


def test_the_banner_opens_every_run(corpus, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path))

    trainer.main()

    out = capsys.readouterr().out
    for row in ART:
        assert row in out
    assert out.lstrip().startswith(ART[0].strip()[:4])  # before anything else the run prints


def test_the_banner_survives_a_run_that_dies_on_its_data(tmp_path, monkeypatch, capsys):
    """It is printed before the corpus is touched, so a failed run still says what it was."""
    monkeypatch.setattr("sys.argv", _argv(tmp_path / "absent", tmp_path))

    with pytest.raises((FileNotFoundError, ValueError)):
        trainer.main()

    assert ART[0] in capsys.readouterr().out


def test_every_validation_row_reaches_the_metrics_csv(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path, "--epochs", "3"))

    trainer.main()

    rows = list(csv.DictReader((tmp_path / "ckpt.metrics.csv").open()))
    assert [row["epoch"] for row in rows] == ["1", "2", "3"]
    assert all(math.isfinite(float(row["denoise_mse"])) for row in rows)


def test_training_with_bond_loss_logs_components_and_gradient_peak(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", _argv(
        corpus, tmp_path, "--epochs", "2", "--bond-loss-weight", "0.05",
        "--bond-min-alpha-bar", "0.01", "--grad-clip", "0.01",
    ))
    trainer.main()

    with (tmp_path / "ckpt.metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    for row in rows:
        bond = float(row["train_bond_loss"])
        assert bond > 0
        assert float(row["train_loss"]) == pytest.approx(float(row["train_noise_mse"]) + 0.05 * bond)
        assert float(row["train_grad_norm_max"]) > 0.01

    run = json.loads((tmp_path / "ckpt.run.json").read_text(encoding="utf-8"))
    assert run["config"]["bond_loss_weight"] == 0.05
    assert run["config"]["bond_min_alpha_bar"] == 0.01
    assert run["config"]["grad_clip"] == 0.01
    assert set(run["results"]["validation_metrics"]) == {
        "denoise_mse", "denoise_mse_low_t", "denoise_mse_high_t",
    }


def test_the_metrics_csv_carries_one_header(corpus, tmp_path, monkeypatch):
    """Appending per row must not re-write the header each time."""
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path, "--epochs", "2"))

    trainer.main()

    header, *rows = (tmp_path / "ckpt.metrics.csv").read_text().splitlines()
    assert header.startswith("epoch,")
    assert len(rows) == 2
    assert not any(row.startswith("epoch,") for row in rows)


def test_a_metrics_row_is_on_disk_before_the_run_ends(corpus, tmp_path, monkeypatch):
    """A killed run has to leave its completed epochs behind, so rows cannot be buffered."""
    seen = []

    append = trainer.metrics_appender(tmp_path / "live.csv")

    def spy(row):
        append(row)
        seen.append((tmp_path / "live.csv").read_text().count("\n"))

    monkeypatch.setattr(trainer, "metrics_appender", lambda path: spy)
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path, "--epochs", "2"))

    trainer.main()

    assert seen == [2, 3]  # header plus one row, then two rows


def test_the_progress_bar_hands_on_every_batch(corpus, tmp_path):
    loader, _ = trainer.build_loaders(_args(corpus, tmp_path, batch_size=2))
    progress = trainer.EpochProgress(loader, epochs=2)

    assert len(progress) == len(loader)
    assert len(list(progress)) == len(loader)
    assert len(list(progress)) == len(loader)  # a fresh bar, not one exhausted pass


def test_the_progress_bar_counts_epochs_as_it_goes(corpus, tmp_path):
    loader, _ = trainer.build_loaders(_args(corpus, tmp_path, batch_size=2))
    progress = trainer.EpochProgress(loader, epochs=3)

    descriptions = []
    for _ in range(3):
        list(progress)
        descriptions.append(progress.bar.desc)

    assert descriptions == ["epoch 1/3", "epoch 2/3", "epoch 3/3"]


def test_the_bar_shows_the_running_mean_loss(corpus, tmp_path):
    loader, _ = trainer.build_loaders(_args(corpus, tmp_path, batch_size=2))
    progress = trainer.EpochProgress(loader, epochs=1)
    iter(progress)

    progress.report_loss(2.0)
    progress.report_loss(4.0)

    assert "3.0000" in progress.bar.postfix  # the mean, not the latest


def test_each_epoch_restarts_the_running_mean(corpus, tmp_path):
    loader, _ = trainer.build_loaders(_args(corpus, tmp_path, batch_size=2))
    progress = trainer.EpochProgress(loader, epochs=2)

    iter(progress)
    progress.report_loss(10.0)
    iter(progress)
    progress.report_loss(1.0)

    assert "1.0000" in progress.bar.postfix


def test_the_reporting_task_passes_the_loss_through_untouched(corpus, tmp_path):
    """It must report the loss, not replace it: the returned tensor is what backward() uses."""
    loader, _ = trainer.build_loaders(_args(corpus, tmp_path, batch_size=2))
    progress = trainer.EpochProgress(loader, epochs=1)
    iter(progress)

    value = torch.tensor(2.5, requires_grad=True)

    class Inner:
        def loss(self, model, batch):
            return value

        def evaluate(self, model, loader, device):
            return {"denoise_mse": 0.5}

    wrapped = trainer.ReportingTask(Inner(), progress)
    returned = wrapped.loss(model=None, batch=None)

    assert returned is value
    assert returned.requires_grad
    assert "2.5000" in progress.bar.postfix
    assert wrapped.evaluate(None, loader, torch.device("cpu")) == {"denoise_mse": 0.5}


@pytest.mark.parametrize("architecture, expected", [
    ([], {"radial_init": "legacy", "normalization": "none", "gate_activation": "sigmoid",
          "irreps_layout": "sorted", "residual": "none", "node_mixing": "none",
          "residual_scale": 1.0}),
    (["--radial-init", "forward", "--normalization", "rms", "--gate-activation", "silu",
      "--residual", "identity", "--node-mixing", "contractions",
      "--residual-scale", "0.408"],
     {"radial_init": "forward", "normalization": "rms", "gate_activation": "silu",
      "irreps_layout": "sorted", "residual": "identity",
      "node_mixing": "contractions", "residual_scale": 0.408}),
    (["--radial-init", "legacy", "--normalization", "none", "--irreps-layout", "unsorted"],
     {"radial_init": "legacy", "normalization": "none", "gate_activation": "sigmoid",
      "irreps_layout": "unsorted", "residual": "none", "node_mixing": "none",
          "residual_scale": 1.0}),
])
def test_nequip_architecture_options_round_trip_through_the_sampler(
    corpus, tmp_path, monkeypatch, architecture, expected,
):
    """The checkpoint names its architecture, and the sampler rebuilds the one that loads."""
    monkeypatch.setattr("sys.argv", _argv(
        corpus, tmp_path, "--backbone", "nequip-e3", "--irreps-target", "16x0e+16x1o+2x2e",
        *architecture,
    ))
    trainer.main()

    metadata = torch.load(tmp_path / "ckpt.pt", map_location="cpu", weights_only=True)["metadata"]
    assert {key: metadata[key] for key in expected} == expected

    model, _, _, _ = sampler_module.load_run(tmp_path / "ckpt.pt", torch.device("cpu"))
    has_norm = [layer.norm is not None for layer in model.backbone.layers]
    assert all(has_norm) == (expected["normalization"] == "rms")


def test_sampler_rebuilds_the_legacy_architecture_when_metadata_predates_it(
    corpus, tmp_path, monkeypatch,
):
    """Checkpoints written before the correction name no architecture; they are not the new one."""
    monkeypatch.setattr("sys.argv", _argv(
        corpus, tmp_path, "--backbone", "nequip-e3", "--irreps-target", "16x0e+16x1o+2x2e",
        "--radial-init", "legacy", "--normalization", "none", "--irreps-layout", "unsorted",
    ))
    trainer.main()

    checkpoint_path = tmp_path / "ckpt.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for key in ("radial_init", "normalization", "gate_activation", "irreps_layout", "residual",
                "node_mixing", "residual_scale"):
        del checkpoint["metadata"][key]
    torch.save(checkpoint, checkpoint_path)

    model, _, _, _ = sampler_module.load_run(checkpoint_path, torch.device("cpu"))

    assert all(layer.norm is None for layer in model.backbone.layers)
    assert all(
        layer.message_mix.irreps_in == layer.tp.irreps_out for layer in model.backbone.layers
    )


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], 4),                        # hidden_dim 16 in _argv, so a quarter is 4
        (["--tensor-dim", "3"], 3),
    ],
)
def test_painn2_tensor_dim_round_trips_through_the_sampler(
    corpus, tmp_path, monkeypatch, flags, expected,
):
    """The checkpoint names the rank-2 width, so the sampler rebuilds weights that load."""
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path, "--backbone", "painn2", *flags))
    trainer.main()

    metadata = torch.load(tmp_path / "ckpt.pt", map_location="cpu", weights_only=True)["metadata"]
    # Resolved, not left as None: the default must not be re-derived at load time.
    assert metadata["tensor_dim"] == expected

    model, _, _, _ = sampler_module.load_run(tmp_path / "ckpt.pt", torch.device("cpu"))
    assert model.backbone.tensor_dim == expected
    assert all(layer.channel_Uq.weight.shape == (expected, expected) for layer in model.backbone.layers)


def test_tensor_dim_is_refused_for_other_backbones(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path, "--backbone", "painn", "--tensor-dim", "8"))
    with pytest.raises(SystemExit):
        trainer.main()


def test_tensor_dim_cannot_be_changed_when_resuming(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", _argv(corpus, tmp_path, "--backbone", "painn2", "--tensor-dim", "3"))
    trainer.main()

    monkeypatch.setattr("sys.argv", _argv(
        corpus, tmp_path, "--backbone", "painn2", "--tensor-dim", "5",
        "--epochs", "2", "--resume-from", str(tmp_path / "ckpt.last.pt"),
    ))
    with pytest.raises(SystemExit):
        trainer.main()
