"""Typed configuration for the Lab 7 compression workflow."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]


@dataclass(frozen=True)
class PathConfig:
    """Filesystem paths used by Lab 7."""

    data_dir: Path
    results_dir: Path
    checkpoint_dir: Path


@dataclass(frozen=True)
class DataConfig:
    """Fashion-MNIST split sizes."""

    train_size: int
    validation_size: int


@dataclass(frozen=True)
class TrainingConfig:
    """Training budgets and optimizer settings."""

    baseline_epochs: int
    finetune_epochs: int
    student_epochs: int
    batch_size: int
    num_workers: int
    learning_rate: float
    weight_decay: float


@dataclass(frozen=True)
class PruningConfig:
    """Required unstructured and structured pruning targets."""

    unstructured_sparsities: tuple[float, ...]
    structured_amounts: tuple[float, ...]


@dataclass(frozen=True)
class DistillationConfig:
    """Knowledge-distillation constants from the manual."""

    temperature: float
    alpha: float


@dataclass(frozen=True)
class BenchmarkConfig:
    """Latency and energy benchmark repetition counts."""

    warmup_runs: int
    timed_runs: int
    energy_iterations: int


@dataclass(frozen=True)
class LabConfig:
    """Complete immutable Lab 7 configuration."""

    seed: int
    device: str
    paths: PathConfig
    data: DataConfig
    training: TrainingConfig
    pruning: PruningConfig
    distillation: DistillationConfig
    benchmark: BenchmarkConfig

    def with_paths(
        self,
        *,
        data_dir: Path | None = None,
        results_dir: Path | None = None,
        checkpoint_dir: Path | None = None,
    ) -> LabConfig:
        """Return a copy with selected paths replaced."""
        return replace(
            self,
            paths=replace(
                self.paths,
                data_dir=data_dir or self.paths.data_dir,
                results_dir=results_dir or self.paths.results_dir,
                checkpoint_dir=checkpoint_dir or self.paths.checkpoint_dir,
            ),
        )

    def with_data_sizes(self, *, train_size: int, validation_size: int) -> LabConfig:
        """Return a copy with alternate split sizes for controlled tests."""
        if train_size <= 0 or validation_size <= 0:
            raise ValueError("data split sizes must be positive")
        return replace(
            self,
            data=DataConfig(train_size=train_size, validation_size=validation_size),
        )


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping")
    return value


def _positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _number(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric")
    return float(value)


def _fraction_tuple(value: Any, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list")
    values = tuple(_number(item, name) for item in value)
    if any(item < 0.0 or item >= 1.0 for item in values):
        raise ValueError(f"{name} values must be in [0, 1)")
    return values


def load_config(path: Path) -> LabConfig:
    """Load and validate a Lab 7 YAML configuration."""
    root = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "config")
    paths = _mapping(root.get("paths"), "paths")
    data = _mapping(root.get("data"), "data")
    training = _mapping(root.get("training"), "training")
    pruning = _mapping(root.get("pruning"), "pruning")
    distillation = _mapping(root.get("distillation"), "distillation")
    benchmark = _mapping(root.get("benchmark"), "benchmark")

    alpha = _number(distillation.get("alpha"), "distillation.alpha")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("distillation.alpha must be in [0, 1]")

    return LabConfig(
        seed=_non_negative_int(root.get("seed"), "seed"),
        device=str(root.get("device", "cpu")),
        paths=PathConfig(
            data_dir=Path(str(paths.get("data_dir"))),
            results_dir=Path(str(paths.get("results_dir"))),
            checkpoint_dir=Path(str(paths.get("checkpoint_dir"))),
        ),
        data=DataConfig(
            train_size=_positive_int(data.get("train_size"), "data.train_size"),
            validation_size=_positive_int(
                data.get("validation_size"), "data.validation_size"
            ),
        ),
        training=TrainingConfig(
            baseline_epochs=_positive_int(
                training.get("baseline_epochs"), "training.baseline_epochs"
            ),
            finetune_epochs=_positive_int(
                training.get("finetune_epochs"), "training.finetune_epochs"
            ),
            student_epochs=_positive_int(
                training.get("student_epochs"), "training.student_epochs"
            ),
            batch_size=_positive_int(training.get("batch_size"), "training.batch_size"),
            num_workers=_non_negative_int(
                training.get("num_workers"), "training.num_workers"
            ),
            learning_rate=_number(
                training.get("learning_rate"), "training.learning_rate"
            ),
            weight_decay=_number(training.get("weight_decay"), "training.weight_decay"),
        ),
        pruning=PruningConfig(
            unstructured_sparsities=_fraction_tuple(
                pruning.get("unstructured_sparsities"),
                "pruning.unstructured_sparsities",
            ),
            structured_amounts=_fraction_tuple(
                pruning.get("structured_amounts"), "pruning.structured_amounts"
            ),
        ),
        distillation=DistillationConfig(
            temperature=_number(
                distillation.get("temperature"), "distillation.temperature"
            ),
            alpha=alpha,
        ),
        benchmark=BenchmarkConfig(
            warmup_runs=_non_negative_int(
                benchmark.get("warmup_runs"), "benchmark.warmup_runs"
            ),
            timed_runs=_positive_int(
                benchmark.get("timed_runs"), "benchmark.timed_runs"
            ),
            energy_iterations=_positive_int(
                benchmark.get("energy_iterations"), "benchmark.energy_iterations"
            ),
        ),
    )
