"""Measure five-fold HearSafe robustness under controlled perturbations."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score  # type: ignore[import-untyped]

from project.src.config import load_config
from project.src.data import audit_subset, load_subset_records, load_waveform
from project.src.deployment import (
    batched_logits,
    confidence_and_predictions,
    load_fp32_model,
)
from project.src.features import LogMelExtractor
from project.src.robustness import apply_condition

CONDITIONS = (
    "clean",
    "quiet_25_percent",
    "time_shift_500ms",
    "noise_20db",
    "noise_10db",
)


def run(config_path: Path = Path("project/config.yaml")) -> dict[str, Any]:
    config = load_config(config_path)
    records = load_subset_records(config.paths.metadata_csv, config.classes)
    audit_subset(records, config.classes)
    extractor = LogMelExtractor(config.audio).eval()
    deployment = json.loads(
        (config.paths.results_dir / "deployment_summary.json").read_text(
            encoding="utf-8"
        )
    )
    threshold = float(deployment["confidence_thresholds"]["fp32"]["threshold"])
    fold_rows: list[dict[str, int | float | str]] = []
    recall_rows: list[dict[str, int | float | str]] = []

    for fold in config.training.folds:
        fold_records = [record for record in records if record.fold == fold]
        targets = np.asarray([record.target for record in fold_records])
        model = load_fp32_model(
            config, config.paths.artifacts_dir / f"cnn_fold_{fold}.pt"
        )
        for condition_index, condition in enumerate(CONDITIONS):
            feature_rows = []
            for record_index, record in enumerate(fold_records):
                waveform = load_waveform(
                    config.paths.audio_dir / record.filename, config.audio
                )
                generator = torch.Generator().manual_seed(
                    config.seed + fold * 10_000 + condition_index * 1_000 + record_index
                )
                perturbed = apply_condition(
                    waveform,
                    condition,
                    sample_rate=config.audio.sample_rate,
                    generator=generator,
                )
                feature_rows.append(extractor(perturbed).numpy())
            features = np.stack(feature_rows).astype(np.float32)
            logits = batched_logits(model, features)
            confidence, predictions = confidence_and_predictions(logits)
            accepted = confidence >= threshold
            correct = predictions == targets
            macro_f1 = float(
                f1_score(
                    targets,
                    predictions,
                    labels=np.arange(len(config.classes)),
                    average="macro",
                    zero_division=0,
                )
            )
            recalls = recall_score(
                targets,
                predictions,
                labels=np.arange(len(config.classes)),
                average=None,
                zero_division=0,
            )
            fold_rows.append(
                {
                    "condition": condition,
                    "validation_fold": fold,
                    "accuracy": float(accuracy_score(targets, predictions)),
                    "macro_f1": macro_f1,
                    "coverage": float(accepted.mean()),
                    "selective_accuracy": (
                        float(correct[accepted].mean()) if accepted.any() else 0.0
                    ),
                }
            )
            for category, recall in zip(config.classes, recalls, strict=True):
                recall_rows.append(
                    {
                        "condition": condition,
                        "validation_fold": fold,
                        "category": category,
                        "recall": float(recall),
                    }
                )
        print(f"[robustness] evaluated fold {fold}", flush=True)

    summary: dict[str, Any] = {
        "evaluation": "five-fold out-of-fold FP32 checkpoints",
        "confidence_threshold": threshold,
        "caveat": (
            "These deterministic synthetic perturbations probe sensitivity but do "
            "not replace evaluation on independently recorded real-world audio."
        ),
        "conditions": {},
    }
    for condition in CONDITIONS:
        rows = [row for row in fold_rows if row["condition"] == condition]
        summary["conditions"][condition] = {
            key: float(np.mean([float(row[key]) for row in rows]))
            for key in ("accuracy", "macro_f1", "coverage", "selective_accuracy")
        }

    with (config.paths.results_dir / "robustness_folds.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(fold_rows)
    with (config.paths.results_dir / "robustness_per_class.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(recall_rows[0]))
        writer.writeheader()
        writer.writerows(recall_rows)
    (config.paths.results_dir / "robustness_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    labels = [condition.replace("_", " ") for condition in CONDITIONS]
    macro_f1_values = [summary["conditions"][name]["macro_f1"] for name in CONDITIONS]
    coverage_values = [summary["conditions"][name]["coverage"] for name in CONDITIONS]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(labels, macro_f1_values, color="#2563eb")
    axes[0].axhline(0.75, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Macro-F1 under perturbation")
    axes[0].set_ylim(0, 1)
    axes[1].bar(labels, coverage_values, color="#16a34a")
    axes[1].set_title("Confidence-threshold coverage")
    axes[1].set_ylim(0, 1)
    for axis in axes:
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("HearSafe Robustness Stress Test", fontweight="bold")
    figure.tight_layout()
    figure.savefig(config.paths.results_dir / "robustness_stress_test.png", dpi=180)
    plt.close(figure)
    return summary


if __name__ == "__main__":
    run()
