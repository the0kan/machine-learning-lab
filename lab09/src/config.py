"""Typed configuration for the Lab 9 controlled benchmark protocol."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml  # type: ignore[import-untyped]


@dataclass(frozen=True)
class Lab9Config:
    """All fixed inputs required to reproduce Lab 9 measurements."""

    seed: int
    warmup_runs: int
    timed_runs: int
    batch_sizes: tuple[int, ...]
    thread_counts: tuple[int, ...]
    matrix_sizes: tuple[int, ...]
    thread_batch_size: int
    published_memory_bandwidth_gbps: float
    roofline_warmup_runs: int
    roofline_timed_runs: int
    energy_training_epochs: int
    energy_inference_passes: int
    codecarbon_country_iso_code: str
    codecarbon_default_cpu_power_watts: int
    results_dir: Path
    artifacts_dir: Path
    baseline_state: Path
    onnx_model: Path


def _positive_tuple(raw: Any, name: str) -> tuple[int, ...]:
    values = tuple(int(value) for value in cast(list[Any], raw))
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"{name} must contain positive integers")
    return values


def load_config(path: Path) -> Lab9Config:
    """Read and validate the YAML benchmark configuration."""
    raw = cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))
    paths = cast(dict[str, str], raw["paths"])
    batch_sizes = _positive_tuple(raw["batch_sizes"], "batch_sizes")
    if 1 not in batch_sizes:
        raise ValueError("batch_sizes must include batch size 1")
    config = Lab9Config(
        seed=int(raw["seed"]),
        warmup_runs=int(raw["warmup_runs"]),
        timed_runs=int(raw["timed_runs"]),
        batch_sizes=batch_sizes,
        thread_counts=_positive_tuple(raw["thread_counts"], "thread_counts"),
        matrix_sizes=_positive_tuple(raw["matrix_sizes"], "matrix_sizes"),
        thread_batch_size=int(raw["thread_batch_size"]),
        published_memory_bandwidth_gbps=float(raw["published_memory_bandwidth_gbps"]),
        roofline_warmup_runs=int(raw.get("roofline_warmup_runs", 2)),
        roofline_timed_runs=int(raw.get("roofline_timed_runs", 5)),
        energy_training_epochs=int(raw.get("energy_training_epochs", 1)),
        energy_inference_passes=int(raw.get("energy_inference_passes", 1)),
        codecarbon_country_iso_code=str(raw.get("codecarbon_country_iso_code", "POL")),
        codecarbon_default_cpu_power_watts=int(
            raw.get("codecarbon_default_cpu_power_watts", 30)
        ),
        results_dir=Path(paths["results_dir"]),
        artifacts_dir=Path(paths["artifacts_dir"]),
        baseline_state=Path(paths["baseline_state"]),
        onnx_model=Path(paths["onnx_model"]),
    )
    if config.warmup_runs < 0 or config.timed_runs <= 0:
        raise ValueError("benchmark repetitions are invalid")
    if config.thread_batch_size <= 0 or config.published_memory_bandwidth_gbps <= 0.0:
        raise ValueError("thread batch size and memory bandwidth must be positive")
    if config.roofline_warmup_runs < 0 or config.roofline_timed_runs <= 0:
        raise ValueError("roofline repetitions are invalid")
    if config.energy_training_epochs <= 0 or config.energy_inference_passes <= 0:
        raise ValueError("energy workload repetitions must be positive")
    if config.codecarbon_default_cpu_power_watts <= 0:
        raise ValueError("CodeCarbon default CPU power must be positive")
    return config
