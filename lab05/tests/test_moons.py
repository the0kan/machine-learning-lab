from __future__ import annotations

import csv
from pathlib import Path

from lab05.src.train_moons import (
    ARCHITECTURE,
    prepare_moons,
    run_training_benchmark,
    train_custom_engine,
    train_pytorch,
)


def test_custom_engine_training_reduces_binary_cross_entropy() -> None:
    features, targets = prepare_moons(n_samples=30, seed=42)

    result = train_custom_engine(
        features,
        targets,
        epochs=20,
        learning_rate=0.1,
        seed=42,
    )

    assert result["architecture"] == ARCHITECTURE
    assert result["loss"] == "binary_cross_entropy"
    assert result["final_loss"] < result["initial_loss"]


def test_pytorch_training_reduces_binary_cross_entropy() -> None:
    features, targets = prepare_moons(n_samples=30, seed=42)

    result = train_pytorch(
        features,
        targets,
        epochs=20,
        learning_rate=0.1,
        seed=42,
    )

    assert result["architecture"] == ARCHITECTURE
    assert result["loss"] == "binary_cross_entropy"
    assert result["final_loss"] < result["initial_loss"]


def test_training_benchmark_saves_each_run_and_median_summary(
    tmp_path: Path,
) -> None:
    summary = run_training_benchmark(
        tmp_path,
        runs=2,
        n_samples=20,
        epochs=2,
        learning_rate=0.1,
        seed=42,
    )

    with (tmp_path / "moons_training_runs.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))

    assert len(rows) == 4
    assert {row["engine"] for row in rows} == {"custom_scalar_autograd", "pytorch"}
    assert b"\r\n" not in (tmp_path / "moons_training_runs.csv").read_bytes()
    assert summary["timing_statistic"] == "median"
    assert (tmp_path / "moons_summary.json").is_file()
