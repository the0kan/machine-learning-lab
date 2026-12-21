"""Evaluate confidence rejection, INT8 quality, size, and CPU latency."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score  # type: ignore[import-untyped]

from project.src.config import load_config
from project.src.data import audit_subset, load_subset_records, load_waveform
from project.src.deployment import (
    batched_logits,
    benchmark_latency,
    confidence_and_predictions,
    load_fp32_model,
    select_confidence_threshold,
    serialized_size_bytes,
    static_int8_quantize,
)
from project.src.features import LogMelExtractor
from project.src.run_cnn import load_or_create_features


def _classification_metrics(
    targets: np.ndarray, predictions: np.ndarray, classes: int
) -> tuple[float, float]:
    accuracy = float(accuracy_score(targets, predictions))
    macro_f1 = float(
        f1_score(
            targets,
            predictions,
            labels=np.arange(classes),
            average="macro",
            zero_division=0,
        )
    )
    return accuracy, macro_f1


def _save_tradeoff_plot(summary: dict[str, Any], output: Path) -> None:
    labels = ["FP32", "Static INT8"]
    colors = ["#2563eb", "#16a34a"]
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    values = [
        [summary["fp32"]["macro_f1_mean"], summary["int8"]["macro_f1_mean"]],
        [
            summary["fp32"]["serialized_size_bytes"] / 1024,
            summary["int8"]["serialized_size_bytes"] / 1024,
        ],
        [
            summary["fp32"]["latency"]["preprocessing_and_model_median_ms"],
            summary["int8"]["latency"]["preprocessing_and_model_median_ms"],
        ],
    ]
    titles = ["Five-fold macro-F1", "Serialized size (KiB)", "CPU pipeline median (ms)"]
    for axis, data, title in zip(axes, values, titles, strict=True):
        bars = axis.bar(labels, data, color=colors, width=0.62)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.bar_label(bars, fmt="%.3g", padding=3)
        axis.set_ylim(0, max(data) * 1.25)
    figure.suptitle("HearSafe Deployment Trade-offs", fontweight="bold")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def run(config_path: Path = Path("project/config.yaml")) -> dict[str, Any]:
    config = load_config(config_path)
    records = load_subset_records(config.paths.metadata_csv, config.classes)
    audit_subset(records, config.classes)
    features = load_or_create_features(records, config)
    targets = np.asarray([record.target for record in records], dtype=np.int64)
    folds = np.asarray([record.fold for record in records], dtype=np.int64)
    config.paths.results_dir.mkdir(parents=True, exist_ok=True)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)

    fold_rows: list[dict[str, int | float | str]] = []
    prediction_rows: list[dict[str, int | float | str]] = []
    logits_by_model: dict[str, list[np.ndarray]] = {"fp32": [], "int8": []}
    targets_by_model: dict[str, list[np.ndarray]] = {"fp32": [], "int8": []}
    representative_models: dict[str, torch.nn.Module] = {}
    size_rows: dict[str, list[int]] = {"fp32": [], "int8": []}

    for fold in config.training.folds:
        training_mask = folds != fold
        validation_mask = folds == fold
        checkpoint = config.paths.artifacts_dir / f"cnn_fold_{fold}.pt"
        fp32_model = load_fp32_model(config, checkpoint)
        int8_model = static_int8_quantize(fp32_model, features[training_mask])
        fold_targets = targets[validation_mask]

        for model_name, model in (("fp32", fp32_model), ("int8", int8_model)):
            logits = batched_logits(model, features[validation_mask])
            confidence, predictions = confidence_and_predictions(logits)
            accuracy, macro_f1 = _classification_metrics(
                fold_targets, predictions, len(config.classes)
            )
            size = serialized_size_bytes(model)
            size_rows[model_name].append(size)
            logits_by_model[model_name].append(logits)
            targets_by_model[model_name].append(fold_targets)
            fold_rows.append(
                {
                    "model": model_name,
                    "validation_fold": fold,
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "serialized_size_bytes": size,
                }
            )
            validation_records = [record for record in records if record.fold == fold]
            for record, target, prediction, score in zip(
                validation_records,
                fold_targets,
                predictions,
                confidence,
                strict=True,
            ):
                prediction_rows.append(
                    {
                        "model": model_name,
                        "validation_fold": fold,
                        "filename": record.filename,
                        "target": int(target),
                        "prediction": int(prediction),
                        "confidence": float(score),
                        "correct": int(target == prediction),
                    }
                )
        if fold == config.training.folds[0]:
            representative_models = {"fp32": fp32_model, "int8": int8_model}
        print(f"[deployment] evaluated fold {fold}", flush=True)

    thresholds: dict[str, dict[str, float | bool]] = {}
    model_metrics: dict[str, dict[str, Any]] = {}
    for model_name in ("fp32", "int8"):
        all_logits = np.concatenate(logits_by_model[model_name])
        all_targets = np.concatenate(targets_by_model[model_name])
        confidence, predictions = confidence_and_predictions(all_logits)
        threshold = select_confidence_threshold(
            confidence,
            predictions == all_targets,
            target_accuracy=0.90,
            minimum_coverage=0.50,
        )
        thresholds[model_name] = asdict(threshold)
        rows = [row for row in fold_rows if row["model"] == model_name]
        model_metrics[model_name] = {
            "accuracy_mean": float(np.mean([float(row["accuracy"]) for row in rows])),
            "macro_f1_mean": float(np.mean([float(row["macro_f1"]) for row in rows])),
            "macro_f1_population_std": float(
                np.std([float(row["macro_f1"]) for row in rows])
            ),
            "serialized_size_bytes": int(np.median(size_rows[model_name])),
        }

    representative_fold = config.training.folds[0]
    representative_record = next(
        record for record in records if record.fold == representative_fold
    )
    waveform = load_waveform(
        config.paths.audio_dir / representative_record.filename, config.audio
    )
    extractor = LogMelExtractor(config.audio).eval()
    example = extractor(waveform).unsqueeze(0)
    for model_name, model in representative_models.items():
        latency = benchmark_latency(model, extractor, waveform)
        model_metrics[model_name]["latency"] = asdict(latency)
        artifact = config.paths.artifacts_dir / f"hearsafe_{model_name}_fold_1.ts"
        traced = torch.jit.trace(model.eval(), example)
        torch.jit.save(traced, artifact)
        model_metrics[model_name]["artifact"] = str(artifact)
        model_metrics[model_name]["torchscript_size_bytes"] = artifact.stat().st_size

    quality_drop = (
        model_metrics["fp32"]["macro_f1_mean"] - model_metrics["int8"]["macro_f1_mean"]
    )
    int8_gates = {
        "macro_f1_at_least_0_75": model_metrics["int8"]["macro_f1_mean"] >= 0.75,
        "quality_drop_at_most_0_03": quality_drop <= 0.03,
        "size_at_most_5_mib": model_metrics["int8"]["torchscript_size_bytes"]
        <= 5 * 1024 * 1024,
        "pipeline_median_at_most_50_ms": model_metrics["int8"]["latency"][
            "preprocessing_and_model_median_ms"
        ]
        <= 50.0,
    }
    int8_improves_tradeoff = (
        model_metrics["int8"]["torchscript_size_bytes"]
        < model_metrics["fp32"]["torchscript_size_bytes"]
        or model_metrics["int8"]["latency"]["model_median_ms"]
        < model_metrics["fp32"]["latency"]["model_median_ms"]
    )
    recommended = (
        "int8" if all(int8_gates.values()) and int8_improves_tradeoff else "fp32"
    )
    summary: dict[str, Any] = {
        **model_metrics,
        "confidence_thresholds": thresholds,
        "threshold_note": (
            "Thresholds are development settings selected on aggregated out-of-fold "
            "validation predictions; selective accuracy is descriptive, not an "
            "independent test estimate."
        ),
        "quality_drop_fp32_minus_int8": quality_drop,
        "int8_gates": int8_gates,
        "int8_improves_size_or_model_latency": int8_improves_tradeoff,
        "recommended_model": recommended,
        "representative_fold": representative_fold,
        "classes": list(config.classes),
    }

    with (config.paths.results_dir / "optimization_folds.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(fold_rows)
    with (config.paths.results_dir / "deployment_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    (config.paths.results_dir / "deployment_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _save_tradeoff_plot(summary, config.paths.results_dir / "deployment_tradeoffs.png")
    print(
        f"[deployment] recommended={recommended}, "
        f"INT8 macro-F1={model_metrics['int8']['macro_f1_mean']:.4f}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run()
