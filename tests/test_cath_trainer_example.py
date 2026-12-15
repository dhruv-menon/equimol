"""Tests for examples/trainers/cath_backbone_diffusion.py, the CATH training entry point.

The script is the only place the whole path is wired together — dataset, collate, pipeline,
denoiser, task, Trainer — so these tests check the wiring rather than the science.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from equimol.data.cath import CHAIN_SET, CHAIN_SET_SPLITS
from equimol.structure import StructureBatch

pytestmark = pytest.mark.training

_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "trainers" / "cath_backbone_diffusion.py"
_SPEC = importlib.util.spec_from_file_location("cath_backbone_diffusion_example", _SCRIPT)
trainer = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(trainer)

LETTERS = "ARNDCQEGHILKMFPSTWYV"


def _chain(name: str, residues: int) -> dict:
    """A crude helix, so neighbour distances are protein-like rather than random."""
    coords: dict[str, list] = {atom: [] for atom in ("N", "CA", "C", "O")}
    for r in range(residues):
        angle = r * 1.75
        base = (2.3 * math.cos(angle), 2.3 * math.sin(angle), 1.5 * r)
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
        ema_decay=0.0,
        hidden_dim=16,
        num_layers=1,
        time_dim=8,
        knn=4,
        cutoff=10.0,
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
    assert checkpoint["metadata"]["sigma_data"] == pytest.approx(9.14)
    assert checkpoint["metadata"]["timesteps"] == 20
    assert checkpoint["metadata"]["time_dim"] == 8
    assert checkpoint["select_metric"] == "denoise_mse"
    assert math.isfinite(checkpoint["best_metric"])
    assert "denoise_mse" in capsys.readouterr().out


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
