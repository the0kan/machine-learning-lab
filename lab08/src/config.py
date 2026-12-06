"""Typed configuration for the Lab 8 workflow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]


@dataclass(frozen=True)
class Lab8Config:
    """Validated Lab 8 settings and artifact paths."""

    seed: int
    backend: str
    calibration_images: int
    manual_bits: tuple[int, ...]
    onnx_tolerance: float
    warmup_runs: int
    timed_runs: int
    results_dir: Path
    artifacts_dir: Path
    lab7_checkpoint_dir: Path


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping")
    return value


def _positive_integer(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def load_config(path: Path) -> Lab8Config:
    """Load and validate the Lab 8 YAML file."""
    root = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "config")
    paths = _mapping(root.get("paths"), "paths")
    bits = root.get("manual_bits")
    if not isinstance(bits, list) or tuple(bits) != (8, 4, 2):
        raise ValueError("manual_bits must be [8, 4, 2]")
    tolerance = root.get("onnx_tolerance")
    if not isinstance(tolerance, (float, int)) or tolerance <= 0:
        raise ValueError("onnx_tolerance must be positive")
    return Lab8Config(
        seed=_positive_integer(root.get("seed"), "seed"),
        backend=str(root.get("backend")),
        calibration_images=_positive_integer(
            root.get("calibration_images"), "calibration_images"
        ),
        manual_bits=tuple(int(value) for value in bits),
        onnx_tolerance=float(tolerance),
        warmup_runs=_positive_integer(root.get("warmup_runs"), "warmup_runs"),
        timed_runs=_positive_integer(root.get("timed_runs"), "timed_runs"),
        results_dir=Path(str(paths.get("results_dir"))),
        artifacts_dir=Path(str(paths.get("artifacts_dir"))),
        lab7_checkpoint_dir=Path(str(paths.get("lab7_checkpoint_dir"))),
    )
