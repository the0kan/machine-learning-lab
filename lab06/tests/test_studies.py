from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from lab06.src.config import LabConfig, load_config
from lab06.src.data import DatasetSources
from lab06.src.studies import (
    find_worker_bottleneck,
    run_batch_size_study,
    run_worker_study,
)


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
        training=replace(base.training, epochs=1, batch_size=4, num_workers=0),
        data=replace(base.data, train_size=8, validation_size=4),
        studies=replace(
            base.studies,
            worker_counts=(0,),
            batch_sizes=(4, 8),
            batch_epochs=1,
        ),
        mlflow=replace(base.mlflow, experiment_name="lab06-study-test"),
    )


def _datasets() -> DatasetSources:
    generator = torch.Generator().manual_seed(12)
    images = torch.randn(12, 1, 28, 28, generator=generator)
    labels = torch.arange(12) % 10
    test_images = torch.randn(6, 1, 28, 28, generator=generator)
    test_labels = torch.arange(6) % 10
    return DatasetSources(
        full_train=TensorDataset(images, labels),
        test=TensorDataset(test_images, test_labels),
    )


def test_default_config_contains_exact_manual_study_grids() -> None:
    config = load_config(Path("lab06/config.yaml"))

    assert config.studies.worker_counts == (0, 1, 2, 4, 8)
    assert config.studies.batch_sizes == (32, 64, 128, 256, 512)
    assert config.studies.batch_epochs == 5


def test_find_worker_bottleneck_returns_best_throughput_before_decline() -> None:
    rows = [
        {"num_workers": 0, "samples_per_second": 100.0},
        {"num_workers": 1, "samples_per_second": 140.0},
        {"num_workers": 2, "samples_per_second": 130.0},
        {"num_workers": 4, "samples_per_second": 120.0},
    ]

    assert find_worker_bottleneck(rows) == 1


def test_worker_study_records_throughput_and_persists_schema(tmp_path: Path) -> None:
    config = _config(tmp_path)

    rows = run_worker_study(config, tmp_path, datasets=_datasets())

    assert len(rows) == 1
    assert rows[0]["num_workers"] == 0
    assert rows[0]["epochs"] == 1
    assert float(rows[0]["samples_per_second"]) > 0.0
    assert float(rows[0]["epoch_seconds"]) > 0.0
    assert 0.0 <= float(rows[0]["final_validation_accuracy"]) <= 1.0
    assert (tmp_path / "worker_study.csv").is_file()
    summary = json.loads((tmp_path / "worker_study.json").read_text())
    assert summary["bottleneck_num_workers"] == 0


def test_batch_study_uses_independent_runs_and_records_peak_memory(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    rows = run_batch_size_study(config, tmp_path, datasets=_datasets())

    assert [row["batch_size"] for row in rows] == [4, 8]
    assert all(row["epochs"] == 1 for row in rows)
    assert all(float(row["samples_per_second"]) > 0.0 for row in rows)
    assert all(float(row["peak_memory_mb"]) > 0.0 for row in rows)
    assert all(0.0 <= float(row["final_test_accuracy"]) <= 1.0 for row in rows)
    assert (tmp_path / "batch_size_study.csv").is_file()
    assert (tmp_path / "batch_size_study.json").is_file()
