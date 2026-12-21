"""Typed and validated configuration for HearSafe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml  # type: ignore[import-untyped]


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int
    duration_seconds: float
    n_fft: int
    hop_length: int
    n_mels: int
    f_min: float
    f_max: float


@dataclass(frozen=True)
class ModelConfig:
    channels: tuple[int, int, int]
    hidden_features: int
    dropout: float


@dataclass(frozen=True)
class TrainingConfig:
    folds: tuple[int, ...]
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    early_stopping_patience: int


@dataclass(frozen=True)
class ProjectPaths:
    dataset_root: Path
    metadata_csv: Path
    audio_dir: Path
    results_dir: Path
    artifacts_dir: Path


@dataclass(frozen=True)
class HearSafeConfig:
    seed: int
    classes: tuple[str, ...]
    audio: AudioConfig
    model: ModelConfig
    training: TrainingConfig
    paths: ProjectPaths


def _positive_int(value: Any, name: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be positive")
    return parsed


def load_config(path: Path = Path("project/config.yaml")) -> HearSafeConfig:
    """Load the YAML configuration and reject unsafe experiment settings."""
    raw = cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))
    audio = cast(dict[str, Any], raw["audio"])
    model = cast(dict[str, Any], raw["model"])
    training = cast(dict[str, Any], raw["training"])
    paths = cast(dict[str, str], raw["paths"])
    classes = tuple(str(value) for value in cast(list[Any], raw["classes"]))
    channels = tuple(int(value) for value in cast(list[Any], model["channels"]))
    folds = tuple(int(value) for value in cast(list[Any], training["folds"]))

    if not 2 <= len(classes) <= 100 or len(set(classes)) != len(classes):
        raise ValueError("classes must contain 2 to 100 unique sound categories")
    if len(channels) != 3 or any(value <= 0 for value in channels):
        raise ValueError("model channels must contain three positive widths")
    if folds != (1, 2, 3, 4, 5):
        raise ValueError("training folds must preserve ESC-50 folds 1 through 5")

    audio_config = AudioConfig(
        sample_rate=_positive_int(audio["sample_rate"], "sample_rate"),
        duration_seconds=float(audio["duration_seconds"]),
        n_fft=_positive_int(audio["n_fft"], "n_fft"),
        hop_length=_positive_int(audio["hop_length"], "hop_length"),
        n_mels=_positive_int(audio["n_mels"], "n_mels"),
        f_min=float(audio["f_min"]),
        f_max=float(audio["f_max"]),
    )
    if audio_config.duration_seconds <= 0.0:
        raise ValueError("duration_seconds must be positive")
    if (
        not 0.0
        <= audio_config.f_min
        < audio_config.f_max
        <= audio_config.sample_rate / 2
    ):
        raise ValueError("Mel frequency limits must fit the Nyquist range")

    model_config = ModelConfig(
        channels=cast(tuple[int, int, int], channels),
        hidden_features=_positive_int(model["hidden_features"], "hidden_features"),
        dropout=float(model["dropout"]),
    )
    if not 0.0 <= model_config.dropout < 1.0:
        raise ValueError("dropout must be in [0, 1)")

    training_config = TrainingConfig(
        folds=folds,
        batch_size=_positive_int(training["batch_size"], "batch_size"),
        epochs=_positive_int(training["epochs"], "epochs"),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        early_stopping_patience=_positive_int(
            training["early_stopping_patience"], "early_stopping_patience"
        ),
    )
    if training_config.learning_rate <= 0.0 or training_config.weight_decay < 0.0:
        raise ValueError("optimizer settings are invalid")

    return HearSafeConfig(
        seed=int(raw["seed"]),
        classes=classes,
        audio=audio_config,
        model=model_config,
        training=training_config,
        paths=ProjectPaths(**{name: Path(value) for name, value in paths.items()}),
    )
