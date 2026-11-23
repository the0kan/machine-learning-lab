"""Training, evaluation, checkpointing, and MLflow logging for Lab 6."""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, TypeAlias, cast

import mlflow  # type: ignore[import-untyped]
import numpy as np
import torch
from torch import nn
from torch.optim import SGD, Adam, Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LRScheduler,
    ReduceLROnPlateau,
    StepLR,
)
from torch.utils.data import DataLoader

from lab06.src.config import LabConfig
from lab06.src.data import LoaderBundle, seed_everything
from lab06.src.model import CNNClassifier

Scheduler: TypeAlias = LRScheduler | ReduceLROnPlateau


@dataclass(frozen=True)
class LoopMetrics:
    """Aggregate metrics from one loader pass."""

    loss: float
    accuracy: float
    samples: int
    seconds: float
    samples_per_second: float
    optimizer_steps: int = 0


@dataclass(frozen=True)
class EpochMetrics:
    """Training and validation evidence for one epoch."""

    epoch: int
    train_loss: float
    train_accuracy: float
    validation_loss: float
    validation_accuracy: float
    learning_rate: float
    epoch_seconds: float
    samples_per_second: float
    optimizer_steps: int


@dataclass(frozen=True)
class CheckpointState:
    """Restored non-model state required to continue training."""

    epoch: int
    history: tuple[EpochMetrics, ...]
    best_metric: float


@dataclass(frozen=True)
class TrainingResult:
    """Completed training run and its persisted evidence."""

    history: tuple[EpochMetrics, ...]
    test_loss: float
    test_accuracy: float
    start_epoch: int
    end_epoch: int
    last_checkpoint: Path
    best_checkpoint: Path
    run_id: str


def build_optimizer(
    model: nn.Module,
    config: LabConfig,
    optimizer_name: str | None = None,
) -> Optimizer:
    """Build Adam or SGD with momentum from the configuration."""
    name = (optimizer_name or config.training.optimizer).lower()
    if name == "adam":
        return Adam(model.parameters(), lr=config.training.learning_rate)
    if name == "sgd":
        return SGD(
            model.parameters(),
            lr=config.training.learning_rate,
            momentum=config.training.momentum,
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def build_scheduler(
    optimizer: Optimizer,
    config: LabConfig,
    scheduler_name: str,
    epochs: int,
) -> Scheduler:
    """Build one of the three schedules required by the manual."""
    name = scheduler_name.lower()
    if name == "step":
        return StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.5)
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if name == "plateau":
        return ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    raise ValueError(f"Unsupported scheduler: {name}")


def train_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    *,
    accumulation_steps: int = 1,
) -> LoopMetrics:
    """Train for one epoch with correct partial-window accumulation."""
    if accumulation_steps <= 0:
        raise ValueError("accumulation_steps must be positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    optimizer_steps = 0
    batch_count = len(loader)
    start = perf_counter()

    for batch_index, (features, labels) in enumerate(loader):
        features = cast(torch.Tensor, features).to(device)
        labels = cast(torch.Tensor, labels).to(device)
        logits = model(features)
        loss = cast(torch.Tensor, criterion(logits, labels))

        window_start = (batch_index // accumulation_steps) * accumulation_steps
        window_size = min(accumulation_steps, batch_count - window_start)
        (loss / window_size).backward()  # type: ignore[no-untyped-call]

        is_window_end = (batch_index + 1) % accumulation_steps == 0
        is_final_batch = batch_index + 1 == batch_count
        if is_window_end or is_final_batch:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1

        sample_count = int(labels.size(0))
        total_loss += float(loss.item()) * sample_count
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_samples += sample_count

    seconds = perf_counter() - start
    if total_samples == 0:
        raise ValueError("training loader must contain at least one sample")
    return LoopMetrics(
        loss=total_loss / total_samples,
        accuracy=total_correct / total_samples,
        samples=total_samples,
        seconds=seconds,
        samples_per_second=total_samples / seconds,
        optimizer_steps=optimizer_steps,
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> LoopMetrics:
    """Evaluate average loss and accuracy without building a graph."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    start = perf_counter()
    with torch.inference_mode():
        for features, labels in loader:
            features = cast(torch.Tensor, features).to(device)
            labels = cast(torch.Tensor, labels).to(device)
            logits = model(features)
            loss = cast(torch.Tensor, criterion(logits, labels))
            sample_count = int(labels.size(0))
            total_loss += float(loss.item()) * sample_count
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_samples += sample_count
    seconds = perf_counter() - start
    if total_samples == 0:
        raise ValueError("evaluation loader must contain at least one sample")
    return LoopMetrics(
        loss=total_loss / total_samples,
        accuracy=total_correct / total_samples,
        samples=total_samples,
        seconds=seconds,
        samples_per_second=total_samples / seconds,
    )


def _compatibility_signature(config: LabConfig) -> dict[str, Any]:
    return {
        "model": "CNNClassifier",
        "optimizer": config.training.optimizer,
        "scheduler": config.training.scheduler,
        "learning_rate": config.training.learning_rate,
        "accumulation_steps": config.training.accumulation_steps,
    }


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Scheduler,
    epoch: int,
    history: tuple[EpochMetrics, ...],
    config: LabConfig,
    best_metric: float,
) -> None:
    """Save complete train state, history, compatibility, and RNG state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "history": [asdict(metrics) for metrics in history],
            "best_metric": best_metric,
            "compatibility": _compatibility_signature(config),
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
        },
        path,
    )


def load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Scheduler,
    expected_config: LabConfig,
) -> CheckpointState:
    """Restore complete state after validating the run configuration."""
    payload = cast(dict[str, Any], torch.load(path, map_location="cpu"))
    if payload["compatibility"] != _compatibility_signature(expected_config):
        raise ValueError("Checkpoint is incompatible with the requested configuration")
    model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    scheduler.load_state_dict(payload["scheduler_state"])
    random.setstate(payload["python_random_state"])
    np.random.set_state(payload["numpy_random_state"])
    torch.set_rng_state(payload["torch_random_state"])
    history = tuple(EpochMetrics(**row) for row in payload["history"])
    return CheckpointState(
        epoch=int(payload["epoch"]),
        history=history,
        best_metric=float(payload["best_metric"]),
    )


def _step_scheduler(scheduler: Scheduler, validation_loss: float) -> None:
    if isinstance(scheduler, ReduceLROnPlateau):
        scheduler.step(validation_loss)
    else:
        scheduler.step()


def run_training(
    config: LabConfig,
    *,
    loaders: LoaderBundle,
    model: nn.Module | None = None,
    epochs: int | None = None,
    optimizer_name: str | None = None,
    scheduler_name: str | None = None,
    accumulation_steps: int | None = None,
    run_name: str = "baseline",
    resume_from: Path | None = None,
    stop_after_epoch: int | None = None,
) -> TrainingResult:
    """Run a reproducible training job with MLflow and checkpoints."""
    seed_everything(config.seed)
    device = torch.device(config.device)
    network = (model or CNNClassifier()).to(device)
    optimizer_choice = optimizer_name or config.training.optimizer
    scheduler_choice = scheduler_name or config.training.scheduler
    epoch_budget = epochs or config.training.epochs
    final_epoch = min(stop_after_epoch or epoch_budget, epoch_budget)
    if final_epoch <= 0:
        raise ValueError("stop_after_epoch must be positive")
    accumulation = accumulation_steps or config.training.accumulation_steps
    optimizer = build_optimizer(network, config, optimizer_choice)
    scheduler = build_scheduler(optimizer, config, scheduler_choice, epoch_budget)
    criterion = nn.CrossEntropyLoss()
    history: tuple[EpochMetrics, ...] = ()
    start_epoch = 1
    best_metric = float("-inf")
    if resume_from is not None:
        state = load_checkpoint(
            resume_from,
            model=network,
            optimizer=optimizer,
            scheduler=scheduler,
            expected_config=config,
        )
        history = state.history
        start_epoch = state.epoch + 1
        best_metric = state.best_metric

    checkpoint_directory = config.paths.checkpoint_dir / run_name
    last_checkpoint = checkpoint_directory / "last.pt"
    best_checkpoint = checkpoint_directory / "best.pt"
    summary_path = checkpoint_directory / "summary.json"
    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    if resume_from is not None:
        previous_best = resume_from.with_name("best.pt")
        if previous_best.is_file():
            shutil.copy2(previous_best, best_checkpoint)
    config.paths.mlflow_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(config.paths.mlflow_dir.resolve().as_uri())
    mlflow.set_experiment(config.mlflow.experiment_name)

    with mlflow.start_run(run_name=run_name) as active_run:
        mlflow.log_params(
            {
                "model": type(network).__name__,
                "seed": config.seed,
                "device": config.device,
                "epochs": epoch_budget,
                "batch_size": loaders.train.batch_size,
                "num_workers": loaders.train.num_workers,
                "learning_rate": config.training.learning_rate,
                "optimizer": optimizer_choice,
                "scheduler": scheduler_choice,
                "accumulation_steps": accumulation,
            }
        )
        for epoch in range(start_epoch, final_epoch + 1):
            epoch_start = perf_counter()
            train_metrics = train_epoch(
                network,
                loaders.train,
                criterion,
                optimizer,
                device,
                accumulation_steps=accumulation,
            )
            validation_metrics = evaluate(
                network, loaders.validation, criterion, device
            )
            learning_rate = float(optimizer.param_groups[0]["lr"])
            _step_scheduler(scheduler, validation_metrics.loss)
            epoch_metrics = EpochMetrics(
                epoch=epoch,
                train_loss=train_metrics.loss,
                train_accuracy=train_metrics.accuracy,
                validation_loss=validation_metrics.loss,
                validation_accuracy=validation_metrics.accuracy,
                learning_rate=learning_rate,
                epoch_seconds=perf_counter() - epoch_start,
                samples_per_second=train_metrics.samples_per_second,
                optimizer_steps=train_metrics.optimizer_steps,
            )
            history = (*history, epoch_metrics)
            mlflow.log_metrics(
                {
                    "train_loss": epoch_metrics.train_loss,
                    "train_accuracy": epoch_metrics.train_accuracy,
                    "validation_loss": epoch_metrics.validation_loss,
                    "validation_accuracy": epoch_metrics.validation_accuracy,
                    "learning_rate": epoch_metrics.learning_rate,
                    "samples_per_second": epoch_metrics.samples_per_second,
                },
                step=epoch,
            )
            if epoch_metrics.validation_accuracy > best_metric:
                best_metric = epoch_metrics.validation_accuracy
                save_checkpoint(
                    best_checkpoint,
                    model=network,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    history=history,
                    config=config,
                    best_metric=best_metric,
                )
            save_checkpoint(
                last_checkpoint,
                model=network,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                history=history,
                config=config,
                best_metric=best_metric,
            )

        test_metrics = evaluate(network, loaders.test, criterion, device)
        mlflow.log_metrics(
            {"test_loss": test_metrics.loss, "test_accuracy": test_metrics.accuracy}
        )
        summary = {
            "run_name": run_name,
            "start_epoch": start_epoch,
            "end_epoch": final_epoch,
            "test_loss": test_metrics.loss,
            "test_accuracy": test_metrics.accuracy,
            "history": [asdict(row) for row in history],
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        mlflow.log_artifact(str(last_checkpoint))
        mlflow.log_artifact(str(best_checkpoint))
        mlflow.log_artifact(str(summary_path))
        run_id = active_run.info.run_id

    return TrainingResult(
        history=history,
        test_loss=test_metrics.loss,
        test_accuracy=test_metrics.accuracy,
        start_epoch=start_epoch,
        end_epoch=final_epoch,
        last_checkpoint=last_checkpoint,
        best_checkpoint=best_checkpoint,
        run_id=run_id,
    )
