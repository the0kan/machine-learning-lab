"""Table-driven plots for the Lab 6 report."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _save(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def generate_all_plots(results_directory: Path) -> list[Path]:
    """Generate every graded plot from persisted study tables."""
    outputs: list[Path] = []

    profiler = _rows(results_directory / "profiler_breakdown.csv")
    plt.figure(figsize=(7, 4))
    plt.bar(
        [row["category"].replace("_", " ") for row in profiler],
        [float(row["share_percent"]) for row in profiler],
        color="#2a6f97",
    )
    plt.ylabel("CPU time share (%)")
    plt.title("One-epoch profiler breakdown")
    plt.xticks(rotation=20, ha="right")
    outputs.append(results_directory / "profiler_breakdown.png")
    _save(outputs[-1])

    workers = _rows(results_directory / "worker_study.csv")
    plt.figure(figsize=(6, 4))
    plt.plot(
        [int(row["num_workers"]) for row in workers],
        [float(row["samples_per_second"]) for row in workers],
        marker="o",
    )
    plt.xlabel("DataLoader workers")
    plt.ylabel("Training throughput (samples/s)")
    plt.title("Worker-count bottleneck study")
    plt.grid(alpha=0.25)
    outputs.append(results_directory / "worker_throughput.png")
    _save(outputs[-1])

    batches = _rows(results_directory / "batch_size_study.csv")
    batch_sizes = [int(row["batch_size"]) for row in batches]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(
        batch_sizes,
        [float(row["samples_per_second"]) for row in batches],
        marker="o",
    )
    axes[0].set_ylabel("Samples/s")
    axes[1].plot(
        batch_sizes,
        [float(row["peak_memory_mb"]) for row in batches],
        marker="o",
        color="#bc4749",
    )
    axes[1].set_ylabel("Peak memory (MB)")
    axes[2].plot(
        batch_sizes,
        [float(row["final_test_accuracy"]) * 100 for row in batches],
        marker="o",
        color="#386641",
    )
    axes[2].set_ylabel("Test accuracy (%)")
    for axis in axes:
        axis.set_xlabel("Batch size")
        axis.grid(alpha=0.25)
    figure.suptitle("Batch-size trade-offs")
    outputs.append(results_directory / "batch_tradeoffs.png")
    _save(outputs[-1])

    optimizer_rows = _rows(results_directory / "optimizer_scheduler_study.csv")
    final_by_pair: dict[tuple[str, str], dict[str, str]] = {}
    for row in optimizer_rows:
        key = (row["optimizer"], row["scheduler"])
        if key not in final_by_pair or int(row["epoch"]) > int(
            final_by_pair[key]["epoch"]
        ):
            final_by_pair[key] = row
    labels = [f"{optimizer}+{scheduler}" for optimizer, scheduler in final_by_pair]
    plt.figure(figsize=(9, 4))
    plt.bar(
        labels,
        [float(row["final_test_accuracy"]) * 100 for row in final_by_pair.values()],
        color="#6a4c93",
    )
    plt.ylabel("Final test accuracy (%)")
    plt.title("Equal-budget optimizer and scheduler comparison")
    plt.xticks(rotation=25, ha="right")
    outputs.append(results_directory / "optimizer_scheduler.png")
    _save(outputs[-1])

    accumulation = _rows(results_directory / "accumulation_history.csv")
    plt.figure(figsize=(7, 4))
    for mode in sorted({row["mode"] for row in accumulation}):
        selected = [row for row in accumulation if row["mode"] == mode]
        plt.plot(
            [int(row["epoch"]) for row in selected],
            [float(row["validation_loss"]) for row in selected],
            marker="o",
            label=mode.replace("_", " "),
        )
    plt.xlabel("Epoch")
    plt.ylabel("Validation loss")
    plt.title("Effective batch-size 256 comparison")
    plt.legend()
    plt.grid(alpha=0.25)
    outputs.append(results_directory / "accumulation_comparison.png")
    _save(outputs[-1])

    resume = _rows(results_directory / "resume_comparison.csv")
    plt.figure(figsize=(7, 4))
    plt.plot(
        [int(row["epoch"]) for row in resume],
        [float(row["reference_validation_loss"]) for row in resume],
        marker="o",
        label="uninterrupted",
    )
    plt.plot(
        [int(row["epoch"]) for row in resume],
        [float(row["resumed_validation_loss"]) for row in resume],
        marker="o",
        label="resumed after epoch 3",
    )
    plt.axvline(3.5, color="black", linestyle="--", alpha=0.5)
    plt.xlabel("Epoch")
    plt.ylabel("Validation loss")
    plt.title("Checkpoint resume continuity")
    plt.legend()
    plt.grid(alpha=0.25)
    outputs.append(results_directory / "resume_comparison.png")
    _save(outputs[-1])

    return outputs
