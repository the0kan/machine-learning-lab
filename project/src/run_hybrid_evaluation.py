"""Evaluate compact out-of-fold predictions with optional YAMNet overrides."""

from __future__ import annotations

import csv
import json
import time
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score  # type: ignore[import-untyped]

from project.src.config import load_config
from project.src.data import load_waveform_unbounded
from project.src.yamnet import load_yamnet_runtime, yamnet_scores


def run() -> dict[str, Any]:
    config = load_config()
    runtime = load_yamnet_runtime()
    if runtime is None:
        raise FileNotFoundError("YAMNet assets are required for hybrid evaluation")
    input_path = config.paths.results_dir / "deployment_predictions.csv"
    with input_path.open(encoding="utf-8", newline="") as handle:
        source_rows = [row for row in csv.DictReader(handle) if row["model"] == "fp32"]

    output_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    for index, row in enumerate(source_rows, start=1):
        waveform = load_waveform_unbounded(
            config.paths.audio_dir / row["filename"], config.audio
        )
        started = time.perf_counter_ns()
        scores = yamnet_scores(waveform, config.audio.sample_rate, runtime)
        latencies.append((time.perf_counter_ns() - started) / 1e6)
        compact_prediction = int(row["prediction"])
        compact_confidence = float(row["confidence"])
        auxiliary_label, auxiliary_score = max(scores.items(), key=lambda item: item[1])
        auxiliary_prediction = config.classes.index(auxiliary_label)
        if auxiliary_score > compact_confidence:
            hybrid_prediction = auxiliary_prediction
            hybrid_confidence = auxiliary_score
            source = "yamnet"
        else:
            hybrid_prediction = compact_prediction
            hybrid_confidence = compact_confidence
            source = "compact_cnn"
        output_rows.append(
            {
                "filename": row["filename"],
                "target": int(row["target"]),
                "compact_prediction": compact_prediction,
                "compact_confidence": compact_confidence,
                "auxiliary_prediction": auxiliary_prediction,
                "auxiliary_confidence": auxiliary_score,
                "hybrid_prediction": hybrid_prediction,
                "hybrid_confidence": hybrid_confidence,
                "source": source,
            }
        )
        if index % 250 == 0:
            print(f"[hybrid] evaluated {index}/{len(source_rows)}", flush=True)

    targets = np.asarray([row["target"] for row in output_rows])
    predictions = np.asarray([row["hybrid_prediction"] for row in output_rows])
    labels = np.arange(len(config.classes))
    recalls = recall_score(
        targets, predictions, labels=labels, average=None, zero_division=0
    )
    summary: dict[str, Any] = {
        "evaluation": "five-fold out-of-fold compact predictions plus YAMNet",
        "examples": len(output_rows),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(
            f1_score(
                targets,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "yamnet_override_rate": float(
            np.mean([row["source"] == "yamnet" for row in output_rows])
        ),
        "yamnet_median_ms": float(np.median(latencies)),
        "yamnet_p95_ms": float(np.percentile(latencies, 95)),
        "per_class_recall": {
            category: float(recall)
            for category, recall in zip(config.classes, recalls, strict=True)
        },
    }
    with (config.paths.results_dir / "hybrid_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    (config.paths.results_dir / "hybrid_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[hybrid] macro-F1={summary['macro_f1']:.4f}, "
        f"accuracy={summary['accuracy']:.4f}, "
        f"cough recall={summary['per_class_recall']['coughing']:.4f}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run()
