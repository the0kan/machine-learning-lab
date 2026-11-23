from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from lab06.src.config import LabConfig, load_config
from lab06.src.data import DatasetSources
from lab06.src.studies import run_resume_study


def _config(tmp_path: Path) -> LabConfig:
    base = load_config(Path("lab06/config.yaml"))
    return replace(
        base,
        paths=replace(
            base.paths,
            results_dir=tmp_path / "results",
            checkpoint_dir=tmp_path / "checkpoints",
            mlflow_dir=tmp_path / "mlruns",
        ),
        training=replace(base.training, epochs=4, batch_size=4, num_workers=0),
        data=replace(base.data, train_size=8, validation_size=4),
        studies=replace(base.studies, resume_epochs=4, interrupt_epoch=3),
        mlflow=replace(base.mlflow, experiment_name="lab06-resume-test"),
    )


def _datasets() -> DatasetSources:
    generator = torch.Generator().manual_seed(9)
    images = torch.randn(12, 1, 28, 28, generator=generator)
    labels = torch.arange(12) % 10
    test_images = torch.randn(6, 1, 28, 28, generator=generator)
    test_labels = torch.arange(6) % 10
    return DatasetSources(
        full_train=TensorDataset(images, labels),
        test=TensorDataset(test_images, test_labels),
    )


def test_resume_study_interrupts_at_three_and_continues_at_four(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    summary = run_resume_study(config, tmp_path, datasets=_datasets())

    assert summary["interrupted_epoch"] == 3
    assert summary["resume_start_epoch"] == 4
    assert summary["final_epoch"] == 4
    assert summary["history_epochs"] == [1, 2, 3, 4]
    assert len(summary["history_epochs"]) == len(set(summary["history_epochs"]))
    assert float(summary["resume_boundary_validation_loss_jump"]) >= 0.0
    assert float(summary["max_validation_loss_curve_difference"]) >= 0.0
    assert (tmp_path / "resume_comparison.csv").is_file()
    assert (tmp_path / "resume_summary.json").is_file()
    saved = json.loads((tmp_path / "resume_summary.json").read_text())
    assert saved == summary
