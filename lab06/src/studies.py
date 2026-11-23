"""Controlled worker, batch, optimizer, and resume studies for Lab 6."""

from __future__ import annotations

import csv
import json
import threading
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import mean
from time import sleep
from typing import Any, TypeVar

import psutil  # type: ignore[import-untyped]

from lab06.src.config import LabConfig
from lab06.src.data import DatasetSources, create_dataloaders
from lab06.src.training import run_training

T = TypeVar("T")


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("study rows must not be empty")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _measure_peak_memory(operation: Callable[[], T]) -> tuple[float, T]:
    process = psutil.Process()
    stop = threading.Event()
    peak_bytes = [process.memory_info().rss]

    def sample() -> None:
        while not stop.is_set():
            peak_bytes[0] = max(peak_bytes[0], process.memory_info().rss)
            sleep(0.005)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        result = operation()
    finally:
        stop.set()
        sampler.join()
        peak_bytes[0] = max(peak_bytes[0], process.memory_info().rss)
    return peak_bytes[0] / (1024.0**2), result


def find_worker_bottleneck(rows: list[dict[str, Any]]) -> int:
    """Return the worker count with the highest measured throughput."""
    if not rows:
        raise ValueError("worker study rows must not be empty")
    best = max(rows, key=lambda row: float(row["samples_per_second"]))
    return int(best["num_workers"])


def run_worker_study(
    config: LabConfig,
    output_directory: Path,
    *,
    datasets: DatasetSources | None = None,
) -> list[dict[str, Any]]:
    """Train one epoch for every configured DataLoader worker count."""
    output_directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for worker_count in config.studies.worker_counts:
        loaders = create_dataloaders(
            config,
            num_workers=worker_count,
            datasets=datasets,
        )
        result = run_training(
            config,
            loaders=loaders,
            epochs=1,
            run_name=f"worker-study-{worker_count}",
        )
        metrics = result.history[-1]
        rows.append(
            {
                "num_workers": worker_count,
                "epochs": 1,
                "epoch_seconds": metrics.epoch_seconds,
                "samples_per_second": metrics.samples_per_second,
                "final_validation_accuracy": metrics.validation_accuracy,
                "final_test_accuracy": result.test_accuracy,
                "mlflow_run_id": result.run_id,
            }
        )

    _write_rows(output_directory / "worker_study.csv", rows)
    (output_directory / "worker_study.json").write_text(
        json.dumps(
            {
                "rows": rows,
                "bottleneck_num_workers": find_worker_bottleneck(rows),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return rows


def run_batch_size_study(
    config: LabConfig,
    output_directory: Path,
    *,
    datasets: DatasetSources | None = None,
) -> list[dict[str, Any]]:
    """Train independent models for the configured five-epoch batch grid."""
    output_directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for batch_size in config.studies.batch_sizes:
        loaders = create_dataloaders(
            config,
            batch_size=batch_size,
            datasets=datasets,
        )

        training_operation = partial(
            run_training,
            config,
            loaders=loaders,
            epochs=config.studies.batch_epochs,
            run_name=f"batch-study-{batch_size}",
        )
        peak_memory_mb, result = _measure_peak_memory(training_operation)
        final_metrics = result.history[-1]
        rows.append(
            {
                "batch_size": batch_size,
                "epochs": config.studies.batch_epochs,
                "samples_per_second": mean(
                    metrics.samples_per_second for metrics in result.history
                ),
                "training_seconds": sum(
                    metrics.epoch_seconds for metrics in result.history
                ),
                "peak_memory_mb": peak_memory_mb,
                "final_validation_accuracy": final_metrics.validation_accuracy,
                "final_test_accuracy": result.test_accuracy,
                "mlflow_run_id": result.run_id,
            }
        )

    _write_rows(output_directory / "batch_size_study.csv", rows)
    (output_directory / "batch_size_study.json").write_text(
        json.dumps({"rows": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    return rows


def run_optimizer_scheduler_study(
    config: LabConfig,
    output_directory: Path,
    *,
    datasets: DatasetSources | None = None,
) -> list[dict[str, Any]]:
    """Run all optimizer/scheduler pairs under the same epoch budget."""
    output_directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for optimizer_name in config.studies.optimizers:
        for scheduler_name in config.studies.schedulers:
            loaders = create_dataloaders(config, datasets=datasets)
            result = run_training(
                config,
                loaders=loaders,
                epochs=config.studies.comparison_epochs,
                optimizer_name=optimizer_name,
                scheduler_name=scheduler_name,
                run_name=f"optimizer-{optimizer_name}-{scheduler_name}",
            )
            for metrics in result.history:
                rows.append(
                    {
                        "optimizer": optimizer_name,
                        "scheduler": scheduler_name,
                        "budget_epochs": config.studies.comparison_epochs,
                        **asdict(metrics),
                        "final_test_accuracy": result.test_accuracy,
                        "mlflow_run_id": result.run_id,
                    }
                )

    _write_rows(output_directory / "optimizer_scheduler_study.csv", rows)
    (output_directory / "optimizer_scheduler_study.json").write_text(
        json.dumps({"rows": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    return rows


def run_accumulation_study(
    config: LabConfig,
    output_directory: Path,
    *,
    datasets: DatasetSources | None = None,
) -> list[dict[str, Any]]:
    """Compare a physical batch with an equal effective accumulated batch."""
    output_directory.mkdir(parents=True, exist_ok=True)
    effective_reference = config.studies.reference_batch_size
    effective_accumulated = (
        config.studies.accumulation_batch_size * config.studies.accumulation_steps
    )
    if effective_reference != effective_accumulated:
        raise ValueError("physical and accumulated effective batch sizes must match")

    settings = (
        ("physical_batch", effective_reference, 1),
        (
            "gradient_accumulation",
            config.studies.accumulation_batch_size,
            config.studies.accumulation_steps,
        ),
    )
    summary_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    for mode, physical_batch_size, accumulation_steps in settings:
        loaders = create_dataloaders(
            config,
            batch_size=physical_batch_size,
            datasets=datasets,
        )
        result = run_training(
            config,
            loaders=loaders,
            epochs=config.training.epochs,
            accumulation_steps=accumulation_steps,
            run_name=f"accumulation-{mode}",
        )
        for metrics in result.history:
            history_rows.append(
                {
                    "mode": mode,
                    "physical_batch_size": physical_batch_size,
                    "accumulation_steps": accumulation_steps,
                    "effective_batch_size": effective_reference,
                    **asdict(metrics),
                }
            )
        final_metrics = result.history[-1]
        summary_rows.append(
            {
                "mode": mode,
                "physical_batch_size": physical_batch_size,
                "accumulation_steps": accumulation_steps,
                "effective_batch_size": effective_reference,
                "epochs": config.training.epochs,
                "final_train_loss": final_metrics.train_loss,
                "final_validation_loss": final_metrics.validation_loss,
                "final_validation_accuracy": final_metrics.validation_accuracy,
                "final_test_accuracy": result.test_accuracy,
                "mlflow_run_id": result.run_id,
            }
        )

    _write_rows(output_directory / "accumulation_summary.csv", summary_rows)
    _write_rows(output_directory / "accumulation_history.csv", history_rows)
    physical, accumulated = summary_rows
    payload = {
        "effective_batch_size": effective_reference,
        "rows": summary_rows,
        "final_validation_loss_difference": abs(
            float(physical["final_validation_loss"])
            - float(accumulated["final_validation_loss"])
        ),
        "final_validation_accuracy_difference": abs(
            float(physical["final_validation_accuracy"])
            - float(accumulated["final_validation_accuracy"])
        ),
    }
    (output_directory / "accumulation_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary_rows


def run_resume_study(
    config: LabConfig,
    output_directory: Path,
    *,
    datasets: DatasetSources | None = None,
) -> dict[str, object]:
    """Compare uninterrupted training with an epoch-3 checkpoint resume."""
    output_directory.mkdir(parents=True, exist_ok=True)
    total_epochs = config.studies.resume_epochs
    interrupt_epoch = config.studies.interrupt_epoch

    reference = run_training(
        config,
        loaders=create_dataloaders(config, datasets=datasets),
        epochs=total_epochs,
        run_name="resume-reference",
    )
    interrupted = run_training(
        config,
        loaders=create_dataloaders(config, datasets=datasets),
        epochs=total_epochs,
        stop_after_epoch=interrupt_epoch,
        run_name="resume-interrupted",
    )
    resumed = run_training(
        config,
        loaders=create_dataloaders(config, datasets=datasets),
        epochs=total_epochs,
        resume_from=interrupted.last_checkpoint,
        run_name="resume-resumed",
    )

    reference_by_epoch = {row.epoch: row for row in reference.history}
    resumed_by_epoch = {row.epoch: row for row in resumed.history}
    comparison_rows: list[dict[str, Any]] = []
    for epoch in range(1, total_epochs + 1):
        reference_row = reference_by_epoch[epoch]
        resumed_row = resumed_by_epoch[epoch]
        comparison_rows.append(
            {
                "epoch": epoch,
                "reference_train_loss": reference_row.train_loss,
                "resumed_train_loss": resumed_row.train_loss,
                "reference_validation_loss": reference_row.validation_loss,
                "resumed_validation_loss": resumed_row.validation_loss,
                "validation_loss_difference": abs(
                    reference_row.validation_loss - resumed_row.validation_loss
                ),
                "reference_validation_accuracy": reference_row.validation_accuracy,
                "resumed_validation_accuracy": resumed_row.validation_accuracy,
            }
        )
    _write_rows(output_directory / "resume_comparison.csv", comparison_rows)

    resumed_epochs = [row.epoch for row in resumed.history]
    boundary_before = resumed_by_epoch[interrupt_epoch].validation_loss
    boundary_after = resumed_by_epoch[interrupt_epoch + 1].validation_loss
    summary: dict[str, object] = {
        "interrupted_epoch": interrupt_epoch,
        "resume_start_epoch": interrupt_epoch + 1,
        "final_epoch": resumed.end_epoch,
        "history_epochs": resumed_epochs,
        "resume_boundary_validation_loss_jump": abs(boundary_after - boundary_before),
        "max_validation_loss_curve_difference": max(
            float(row["validation_loss_difference"]) for row in comparison_rows
        ),
        "reference_test_accuracy": reference.test_accuracy,
        "resumed_test_accuracy": resumed.test_accuracy,
        "interrupted_checkpoint": str(interrupted.last_checkpoint),
        "reference_mlflow_run_id": reference.run_id,
        "interrupted_mlflow_run_id": interrupted.run_id,
        "resumed_mlflow_run_id": resumed.run_id,
    }
    (output_directory / "resume_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
