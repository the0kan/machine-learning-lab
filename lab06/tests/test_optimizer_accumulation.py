from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from lab06.src.config import LabConfig, load_config
from lab06.src.data import DatasetSources
from lab06.src.studies import (
    run_accumulation_study,
    run_optimizer_scheduler_study,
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
            comparison_epochs=3,
            optimizers=("sgd", "adam"),
            schedulers=("step", "cosine", "plateau"),
            reference_batch_size=4,
            accumulation_batch_size=2,
            accumulation_steps=2,
        ),
        mlflow=replace(base.mlflow, experiment_name="lab06-optimization-test"),
    )


def _datasets() -> DatasetSources:
    generator = torch.Generator().manual_seed(5)
    images = torch.randn(12, 1, 28, 28, generator=generator)
    labels = torch.arange(12) % 10
    test_images = torch.randn(6, 1, 28, 28, generator=generator)
    test_labels = torch.arange(6) % 10
    return DatasetSources(
        full_train=TensorDataset(images, labels),
        test=TensorDataset(test_images, test_labels),
    )


def test_default_optimizer_study_has_six_equal_ten_epoch_combinations() -> None:
    config = load_config(Path("lab06/config.yaml"))

    assert config.studies.comparison_epochs == 10
    assert len(config.studies.optimizers) * len(config.studies.schedulers) == 6


def test_optimizer_scheduler_study_records_every_epoch_and_learning_rate(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    rows = run_optimizer_scheduler_study(
        config,
        tmp_path,
        datasets=_datasets(),
    )

    combinations = {(row["optimizer"], row["scheduler"]) for row in rows}
    assert combinations == {
        ("sgd", "step"),
        ("sgd", "cosine"),
        ("sgd", "plateau"),
        ("adam", "step"),
        ("adam", "cosine"),
        ("adam", "plateau"),
    }
    assert len(rows) == 6 * 3
    assert {row["epoch"] for row in rows} == {1, 2, 3}
    assert all(float(row["learning_rate"]) > 0.0 for row in rows)
    assert all(row["budget_epochs"] == 3 for row in rows)
    assert (tmp_path / "optimizer_scheduler_study.csv").is_file()
    assert (tmp_path / "optimizer_scheduler_study.json").is_file()


def test_accumulation_study_compares_equal_effective_batch_sizes(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    rows = run_accumulation_study(config, tmp_path, datasets=_datasets())

    assert {row["mode"] for row in rows} == {
        "physical_batch",
        "gradient_accumulation",
    }
    assert {row["effective_batch_size"] for row in rows} == {4}
    physical = next(row for row in rows if row["mode"] == "physical_batch")
    accumulated = next(row for row in rows if row["mode"] == "gradient_accumulation")
    assert physical["physical_batch_size"] == 4
    assert physical["accumulation_steps"] == 1
    assert accumulated["physical_batch_size"] == 2
    assert accumulated["accumulation_steps"] == 2
    assert (tmp_path / "accumulation_summary.csv").is_file()
    assert (tmp_path / "accumulation_history.csv").is_file()
    payload = json.loads((tmp_path / "accumulation_summary.json").read_text())
    assert payload["effective_batch_size"] == 4
    assert "final_validation_accuracy_difference" in payload
