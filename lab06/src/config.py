"""Typed configuration loading and validation for Lab 6."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]


@dataclass(frozen=True)
class PathConfig:
    """Filesystem locations used by the pipeline."""

    data_dir: Path
    results_dir: Path
    checkpoint_dir: Path
    mlflow_dir: Path


@dataclass(frozen=True)
class TrainingConfig:
    """Default training hyperparameters."""

    epochs: int
    batch_size: int
    num_workers: int
    learning_rate: float
    optimizer: str
    momentum: float
    scheduler: str
    accumulation_steps: int


@dataclass(frozen=True)
class DataConfig:
    """Deterministic Fashion-MNIST split sizes."""

    train_size: int
    validation_size: int


@dataclass(frozen=True)
class StudyConfig:
    """Fixed grids and budgets required by the manual."""

    worker_counts: tuple[int, ...]
    batch_sizes: tuple[int, ...]
    schedulers: tuple[str, ...]
    optimizers: tuple[str, ...]
    batch_epochs: int
    comparison_epochs: int
    resume_epochs: int
    interrupt_epoch: int
    accumulation_batch_size: int
    accumulation_steps: int
    reference_batch_size: int


@dataclass(frozen=True)
class ProfilerConfig:
    """PyTorch profiler schedule."""

    wait_steps: int
    warmup_steps: int
    active_steps: int


@dataclass(frozen=True)
class MLflowConfig:
    """Local MLflow experiment settings."""

    experiment_name: str


@dataclass(frozen=True)
class LabConfig:
    """Complete Lab 6 configuration."""

    seed: int
    device: str
    paths: PathConfig
    training: TrainingConfig
    data: DataConfig
    studies: StudyConfig
    profiler: ProfilerConfig
    mlflow: MLflowConfig


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping")
    return value


def _positive(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _float(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric")
    return float(value)


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _integer_tuple(value: Any, name: str, *, allow_zero: bool) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    validator = _non_negative if allow_zero else _positive
    return tuple(validator(item, name) for item in value)


def _string_tuple(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    return tuple(_string(item, name).lower() for item in value)


def load_config(path: Path) -> LabConfig:
    """Load and validate a Lab 6 YAML configuration."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = _mapping(raw, "config")
    paths = _mapping(root.get("paths"), "paths")
    training = _mapping(root.get("training"), "training")
    data = _mapping(root.get("data"), "data")
    studies = _mapping(root.get("studies"), "studies")
    profiler = _mapping(root.get("profiler"), "profiler")
    mlflow = _mapping(root.get("mlflow"), "mlflow")

    optimizer = _string(training.get("optimizer"), "training.optimizer").lower()
    scheduler = _string(training.get("scheduler"), "training.scheduler").lower()
    if optimizer not in {"adam", "sgd"}:
        raise ValueError("training.optimizer must be 'adam' or 'sgd'")
    if scheduler not in {"step", "cosine", "plateau"}:
        raise ValueError("training.scheduler must be step, cosine, or plateau")

    study_optimizers = _string_tuple(studies.get("optimizers"), "studies.optimizers")
    study_schedulers = _string_tuple(studies.get("schedulers"), "studies.schedulers")
    if set(study_optimizers) - {"adam", "sgd"}:
        raise ValueError("studies.optimizers contains an unsupported optimizer")
    if set(study_schedulers) - {"step", "cosine", "plateau"}:
        raise ValueError("studies.schedulers contains an unsupported scheduler")

    config = LabConfig(
        seed=_non_negative(root.get("seed"), "seed"),
        device=_string(root.get("device"), "device"),
        paths=PathConfig(
            data_dir=Path(_string(paths.get("data_dir"), "paths.data_dir")),
            results_dir=Path(_string(paths.get("results_dir"), "paths.results_dir")),
            checkpoint_dir=Path(
                _string(paths.get("checkpoint_dir"), "paths.checkpoint_dir")
            ),
            mlflow_dir=Path(_string(paths.get("mlflow_dir"), "paths.mlflow_dir")),
        ),
        training=TrainingConfig(
            epochs=_positive(training.get("epochs"), "training.epochs"),
            batch_size=_positive(training.get("batch_size"), "training.batch_size"),
            num_workers=_non_negative(
                training.get("num_workers"), "training.num_workers"
            ),
            learning_rate=_float(
                training.get("learning_rate"), "training.learning_rate"
            ),
            optimizer=optimizer,
            momentum=_float(training.get("momentum"), "training.momentum"),
            scheduler=scheduler,
            accumulation_steps=_positive(
                training.get("accumulation_steps"), "training.accumulation_steps"
            ),
        ),
        data=DataConfig(
            train_size=_positive(data.get("train_size"), "data.train_size"),
            validation_size=_positive(
                data.get("validation_size"), "data.validation_size"
            ),
        ),
        studies=StudyConfig(
            worker_counts=_integer_tuple(
                studies.get("worker_counts"), "studies.worker_counts", allow_zero=True
            ),
            batch_sizes=_integer_tuple(
                studies.get("batch_sizes"), "studies.batch_sizes", allow_zero=False
            ),
            schedulers=study_schedulers,
            optimizers=study_optimizers,
            batch_epochs=_positive(studies.get("batch_epochs"), "studies.batch_epochs"),
            comparison_epochs=_positive(
                studies.get("comparison_epochs"), "studies.comparison_epochs"
            ),
            resume_epochs=_positive(
                studies.get("resume_epochs"), "studies.resume_epochs"
            ),
            interrupt_epoch=_positive(
                studies.get("interrupt_epoch"), "studies.interrupt_epoch"
            ),
            accumulation_batch_size=_positive(
                studies.get("accumulation_batch_size"),
                "studies.accumulation_batch_size",
            ),
            accumulation_steps=_positive(
                studies.get("accumulation_steps"), "studies.accumulation_steps"
            ),
            reference_batch_size=_positive(
                studies.get("reference_batch_size"), "studies.reference_batch_size"
            ),
        ),
        profiler=ProfilerConfig(
            wait_steps=_non_negative(profiler.get("wait_steps"), "profiler.wait_steps"),
            warmup_steps=_non_negative(
                profiler.get("warmup_steps"), "profiler.warmup_steps"
            ),
            active_steps=_positive(
                profiler.get("active_steps"), "profiler.active_steps"
            ),
        ),
        mlflow=MLflowConfig(
            experiment_name=_string(
                mlflow.get("experiment_name"), "mlflow.experiment_name"
            )
        ),
    )
    if config.training.learning_rate <= 0.0:
        raise ValueError("training.learning_rate must be positive")
    if config.data.train_size + config.data.validation_size <= 1:
        raise ValueError("data split must contain at least two samples")
    if config.studies.interrupt_epoch >= config.studies.resume_epochs:
        raise ValueError("studies.interrupt_epoch must be below resume_epochs")
    return config
