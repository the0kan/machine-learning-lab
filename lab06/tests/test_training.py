from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import mlflow
import pytest
import torch
from torch import nn
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ReduceLROnPlateau,
    StepLR,
)
from torch.utils.data import DataLoader, TensorDataset

from lab06.src.config import LabConfig, load_config
from lab06.src.data import DatasetSources, LoaderBundle, create_dataloaders
from lab06.src.model import CNNClassifier
from lab06.src.training import (
    EpochMetrics,
    build_optimizer,
    build_scheduler,
    evaluate,
    load_checkpoint,
    run_training,
    save_checkpoint,
    train_epoch,
)


def _config(tmp_path: Path) -> LabConfig:
    base = load_config(Path("lab06/config.yaml"))
    return replace(
        base,
        paths=replace(
            base.paths,
            data_dir=tmp_path / "data",
            results_dir=tmp_path / "results",
            checkpoint_dir=tmp_path / "checkpoints",
            mlflow_dir=tmp_path / "mlruns",
        ),
        training=replace(
            base.training,
            epochs=1,
            batch_size=4,
            num_workers=0,
            learning_rate=0.01,
            accumulation_steps=1,
        ),
        data=replace(base.data, train_size=8, validation_size=4),
        mlflow=replace(base.mlflow, experiment_name="lab06-test"),
    )


def _loaders(config: LabConfig) -> LoaderBundle:
    generator = torch.Generator().manual_seed(42)
    images = torch.randn(12, 1, 28, 28, generator=generator)
    labels = torch.arange(12) % 10
    test_images = torch.randn(6, 1, 28, 28, generator=generator)
    test_labels = torch.arange(6) % 10
    sources = DatasetSources(
        full_train=TensorDataset(images, labels),
        test=TensorDataset(test_images, test_labels),
    )
    return create_dataloaders(config, datasets=sources)


def test_evaluate_calculates_loss_and_accuracy() -> None:
    model = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    loader = DataLoader(
        TensorDataset(torch.tensor([[0.0], [1.0]]), torch.tensor([0, 1])),
        batch_size=2,
    )

    metrics = evaluate(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"))

    assert metrics.loss == pytest.approx(math.log(2.0))
    assert metrics.accuracy == pytest.approx(0.5)
    assert metrics.samples == 2


def test_optimizer_and_scheduler_builders_cover_required_choices(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    model = nn.Linear(2, 2)

    adam = build_optimizer(model, config, optimizer_name="adam")
    sgd = build_optimizer(model, config, optimizer_name="sgd")

    assert isinstance(adam, torch.optim.Adam)
    assert isinstance(sgd, torch.optim.SGD)
    assert isinstance(build_scheduler(adam, config, "step", 10), StepLR)
    assert isinstance(build_scheduler(adam, config, "cosine", 10), CosineAnnealingLR)
    assert isinstance(build_scheduler(adam, config, "plateau", 10), ReduceLROnPlateau)


def test_train_epoch_steps_for_partial_accumulation_window() -> None:
    model = nn.Linear(1, 2)
    loader = DataLoader(
        TensorDataset(
            torch.arange(5, dtype=torch.float32).reshape(-1, 1),
            torch.zeros(5, dtype=torch.long),
        ),
        batch_size=2,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    metrics = train_epoch(
        model,
        loader,
        nn.CrossEntropyLoss(),
        optimizer,
        torch.device("cpu"),
        accumulation_steps=2,
    )

    assert metrics.samples == 5
    assert metrics.optimizer_steps == 2


def test_checkpoint_round_trip_and_incompatible_resume_rejection(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    model = CNNClassifier()
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config, config.training.scheduler, 1)
    history = (
        EpochMetrics(
            epoch=1,
            train_loss=1.0,
            train_accuracy=0.5,
            validation_loss=0.9,
            validation_accuracy=0.6,
            learning_rate=0.01,
            epoch_seconds=0.1,
            samples_per_second=80.0,
            optimizer_steps=2,
        ),
    )
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        history=history,
        config=config,
        best_metric=0.6,
    )

    restored_model = CNNClassifier()
    restored_optimizer = build_optimizer(restored_model, config)
    restored_scheduler = build_scheduler(
        restored_optimizer, config, config.training.scheduler, 1
    )
    state = load_checkpoint(
        checkpoint,
        model=restored_model,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        expected_config=config,
    )

    assert state.epoch == 1
    assert state.history == history
    assert state.best_metric == pytest.approx(0.6)
    for expected, actual in zip(
        model.parameters(), restored_model.parameters(), strict=True
    ):
        assert torch.equal(expected, actual)

    incompatible = replace(
        config,
        training=replace(config.training, optimizer="sgd"),
    )
    with pytest.raises(ValueError, match="incompatible"):
        load_checkpoint(
            checkpoint,
            model=restored_model,
            optimizer=restored_optimizer,
            scheduler=restored_scheduler,
            expected_config=incompatible,
        )


def test_run_training_logs_real_mlflow_run_and_artifacts(tmp_path: Path) -> None:
    config = _config(tmp_path)
    loaders = _loaders(config)

    result = run_training(
        config,
        loaders=loaders,
        run_name="unit-test",
    )

    assert result.end_epoch == 1
    assert len(result.history) == 1
    assert result.last_checkpoint.is_file()
    assert result.best_checkpoint.is_file()
    tracking_uri = config.paths.mlflow_dir.resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(config.mlflow.experiment_name)
    assert experiment is not None
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    assert runs.iloc[0]["params.model"] == "CNNClassifier"
    assert "metrics.validation_accuracy" in runs.columns
    artifacts = mlflow.artifacts.list_artifacts(run_id=result.run_id)
    assert {artifact.path for artifact in artifacts} >= {
        "best.pt",
        "last.pt",
        "summary.json",
    }
