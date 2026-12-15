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
import sys
from pathlib import Path

import pytest
import torch

from equimol.data.cath import CHAIN_SET, CHAIN_SET_SPLITS
from equimol.structure import StructureBatch
from equimol.utils.banner import ART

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
