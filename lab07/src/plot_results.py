"""Generate the graded Lab 7 comparison figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd  # type: ignore[import-untyped]


def _finish(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def generate_plots(results_dir: Path) -> tuple[Path, Path, Path]:
    """Create unstructured, structured, and distillation figures from CSVs."""
    unstructured = pd.read_csv(results_dir / "unstructured_pruning.csv")
    structured = pd.read_csv(results_dir / "structured_pruning.csv")
    distillation = pd.read_csv(results_dir / "distillation.csv")
    baseline = pd.read_csv(results_dir / "baseline.csv").iloc[0]

    plt.figure(figsize=(7.2, 4.6))
    for strategy, group in unstructured.groupby("strategy"):
        ordered = group.sort_values("observed_sparsity")
        plt.plot(
            ordered["observed_sparsity"] * 100,
            ordered["test_accuracy"] * 100,
            marker="o",
            linewidth=2,
            label=strategy.title(),
        )
    plt.xlabel("Observed weight sparsity (%)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Fixed-mask magnitude pruning")
    plt.grid(alpha=0.25)
    plt.legend()
    unstructured_path = results_dir / "unstructured_accuracy_vs_sparsity.png"
    _finish(unstructured_path)

    plt.figure(figsize=(7.2, 4.6))
    structured_with_baseline = pd.concat(
        [
            pd.DataFrame(
                [
                    {
                        "filter_removal": 0.0,
                        "test_accuracy": baseline["test_accuracy"],
                        "channels": "32x64x128",
                    }
                ]
            ),
            structured[["filter_removal", "test_accuracy", "channels"]],
        ],
        ignore_index=True,
    )
    ordered_structured = structured_with_baseline.sort_values("filter_removal")
    plt.plot(
        ordered_structured["filter_removal"] * 100,
        ordered_structured["test_accuracy"] * 100,
        marker="o",
        linewidth=2,
        color="#c44e52",
    )
    for _, row in ordered_structured.iterrows():
        plt.annotate(
            str(row["channels"]),
            (row["filter_removal"] * 100, row["test_accuracy"] * 100),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    plt.xlabel("Convolution filters removed (%)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Physical L2-norm filter pruning")
    plt.ylim(90.0, 93.5)
    plt.grid(alpha=0.25)
    structured_path = results_dir / "structured_accuracy_vs_pruning.png"
    _finish(structured_path)

    ordered_distillation = distillation.set_index("training").loc[
        ["plain", "distilled"]
    ]
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    labels = ["Plain", "Distilled"]
    axes[0].bar(
        labels,
        ordered_distillation["test_accuracy"] * 100,
        color=["#4c72b0", "#55a868"],
    )
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Accuracy")
    axes[1].bar(
        labels, ordered_distillation["dense_bytes"] / 1024, color=["#4c72b0", "#55a868"]
    )
    axes[1].set_ylabel("Dense state size (KiB)")
    axes[1].set_title("Storage")
    axes[2].bar(
        labels, ordered_distillation["latency_ms"], color=["#4c72b0", "#55a868"]
    )
    axes[2].set_ylabel("Median latency (ms)")
    axes[2].set_title("CPU batch-1 latency")
    figure.suptitle("Compact student: plain training vs distillation")
    distillation_path = results_dir / "distillation_comparison.png"
    _finish(distillation_path)
    return unstructured_path, structured_path, distillation_path
