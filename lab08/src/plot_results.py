"""Trade-off plots for the seven Lab 8 deployment variants."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd  # type: ignore[import-untyped]

LABELS = {
    "baseline": "Baseline",
    "pruned": "Pruned",
    "distilled": "Distilled",
    "dynamic_quant": "Dynamic INT8",
    "static_quant": "Static INT8",
    "pruned_quant": "Pruned + INT8",
    "distilled_quant": "Distilled + INT8",
}


def _scatter(
    table: pd.DataFrame,
    *,
    x_column: str,
    x_label: str,
    output_path: Path,
) -> None:
    plt.figure(figsize=(8.4, 5.4))
    for index, row in table.iterrows():
        label = LABELS[str(row["variant"])]
        x_value = float(row[x_column])
        y_value = float(row["test_accuracy"]) * 100.0
        plt.scatter(x_value, y_value, s=70)
        plt.annotate(
            label,
            (x_value, y_value),
            xytext=(6, 6 if index % 2 == 0 else -13),
            textcoords="offset points",
            fontsize=9,
        )
    plt.xlabel(x_label)
    plt.ylabel("Test accuracy (%)")
    plt.title(f"Accuracy vs {x_label}")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def generate_tradeoff_plots(results_dir: Path) -> tuple[Path, Path]:
    """Generate accuracy-latency and accuracy-size evidence plots."""
    table = pd.read_csv(results_dir / "variant_comparison.csv")
    expected = set(LABELS)
    if set(table["variant"]) != expected:
        raise ValueError("variant comparison must contain all seven required models")
    table = table.copy()
    table["model_size_mib"] = table["model_size_bytes"] / (1024**2)
    latency_path = results_dir / "accuracy_vs_latency.png"
    size_path = results_dir / "accuracy_vs_size.png"
    _scatter(
        table,
        x_column="latency_ms",
        x_label="Median CPU latency (ms)",
        output_path=latency_path,
    )
    _scatter(
        table,
        x_column="model_size_mib",
        x_label="Serialized model size (MiB)",
        output_path=size_path,
    )
    return latency_path, size_path
