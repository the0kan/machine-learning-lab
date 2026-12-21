"""Comparison plots for HearSafe baseline and CNN evidence."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _read_folds(
    path: Path, *, default_model: str | None = None
) -> dict[str, dict[int, float]]:
    values: dict[str, dict[int, float]] = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            model = row.get("model") or default_model
            if model is None:
                raise ValueError(f"model column missing from {path}")
            values[model][int(row["validation_fold"])] = float(row["macro_f1"])
    return dict(values)


def generate_model_comparison(results_dir: Path = Path("project/results")) -> Path:
    """Plot fold macro-F1 for dummy, logistic, and compact CNN models."""
    baseline = _read_folds(results_dir / "baseline_folds.csv")
    cnn = _read_folds(results_dir / "cnn_folds.csv", default_model="compact_cnn")
    baseline["compact_cnn"] = next(iter(cnn.values()))
    labels = ["Most frequent", "Log-Mel logistic", "Compact CNN"]
    keys = ["most_frequent", "logmel_logistic_regression", "compact_cnn"]
    folds = np.arange(1, 6)
    width = 0.24
    figure, axis = plt.subplots(figsize=(9, 5))
    for index, (key, label) in enumerate(zip(keys, labels, strict=True)):
        scores = [baseline[key][int(fold)] for fold in folds]
        axis.bar(folds + (index - 1) * width, scores, width=width, label=label)
    axis.axhline(0.75, color="black", linestyle="--", linewidth=1, label="Target 0.75")
    axis.set_xticks(folds)
    axis.set_xlabel("Official ESC-50 validation fold")
    axis.set_ylabel("Macro-F1")
    axis.set_ylim(0.0, 1.0)
    axis.set_title("HearSafe Five-fold Model Comparison")
    axis.legend(loc="lower right")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    output = results_dir / "model_comparison.png"
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return output


if __name__ == "__main__":
    generate_model_comparison()
