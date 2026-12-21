"""Calibrate unknown-sound rejection on a held-out ESC-50 category."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score  # type: ignore[import-untyped]

from project.src.config import load_config
from project.src.data import load_subset_records, load_waveform
from project.src.deployment import confidence_and_predictions, load_fp32_model
from project.src.features import LogMelExtractor


def _select_ood_threshold(
    known_confidence: np.ndarray, unknown_confidence: np.ndarray
) -> dict[str, float]:
    candidates = np.unique(
        np.concatenate((known_confidence, unknown_confidence, np.asarray([0.0, 1.0])))
    )
    best: tuple[float, float, float, float] | None = None
    for threshold in candidates:
        known_coverage = float((known_confidence >= threshold).mean())
        if known_coverage < 0.50:
            continue
        unknown_rejection = float((unknown_confidence < threshold).mean())
        balanced_accuracy = (known_coverage + unknown_rejection) / 2.0
        row = (balanced_accuracy, unknown_rejection, known_coverage, float(threshold))
        if best is None or row > best:
            best = row
    if best is None:
        raise RuntimeError("could not select an OOD threshold")
    balanced_accuracy, unknown_rejection, known_coverage, threshold = best
    return {
        "threshold": threshold,
        "known_coverage": known_coverage,
        "unknown_rejection_rate": unknown_rejection,
        "balanced_accuracy": balanced_accuracy,
    }


def run() -> dict[str, Any]:
    config = load_config()
    extractor = LogMelExtractor(config.audio).eval()
    insect_records = load_subset_records(
        Path("data/esc50/meta/esc50.csv"), ("insects",)
    )
    unknown_rows: list[dict[str, Any]] = []
    for fold in config.training.folds:
        model = load_fp32_model(
            config, config.paths.artifacts_dir / f"cnn_fold_{fold}.pt"
        )
        records = [record for record in insect_records if record.fold == fold]
        features = torch.stack(
            [
                extractor(
                    load_waveform(
                        config.paths.dataset_root / "esc50" / "audio" / record.filename,
                        config.audio,
                    )
                )
                for record in records
            ]
        )
        with torch.inference_mode():
            logits = model(features).detach().cpu().numpy()
        confidences, predictions = confidence_and_predictions(logits)
        for record, confidence, prediction in zip(
            records, confidences, predictions, strict=True
        ):
            unknown_rows.append(
                {
                    "fold": fold,
                    "filename": record.filename,
                    "confidence": float(confidence),
                    "predicted_class": config.classes[int(prediction)],
                }
            )

    with (config.paths.results_dir / "deployment_predictions.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        known_rows = [row for row in csv.DictReader(handle) if row["model"] == "fp32"]
    known_confidence = np.asarray(
        [float(row["confidence"]) for row in known_rows], dtype=np.float64
    )
    unknown_confidence = np.asarray(
        [float(row["confidence"]) for row in unknown_rows], dtype=np.float64
    )
    selection = _select_ood_threshold(known_confidence, unknown_confidence)
    deployment = json.loads(
        (config.paths.results_dir / "deployment_summary.json").read_text(
            encoding="utf-8"
        )
    )
    model_name = str(deployment["recommended_model"])
    deployment_threshold = float(
        deployment["confidence_thresholds"][model_name]["threshold"]
    )
    labels = np.concatenate(
        (np.zeros(len(known_confidence)), np.ones(len(unknown_confidence)))
    )
    unknown_scores = 1.0 - np.concatenate((known_confidence, unknown_confidence))
    summary: dict[str, Any] = {
        "unknown_source": "excluded ESC-50 insects category",
        "known_examples": len(known_confidence),
        "unknown_examples": len(unknown_confidence),
        "auroc": float(roc_auc_score(labels, unknown_scores)),
        **selection,
        "deployment_threshold": deployment_threshold,
        "known_coverage_at_deployment_threshold": float(
            (known_confidence >= deployment_threshold).mean()
        ),
        "unknown_rejection_at_deployment_threshold": float(
            (unknown_confidence < deployment_threshold).mean()
        ),
        "note": (
            "The threshold is calibrated on one explicit held-out category and does "
            "not guarantee rejection of every unseen sound."
        ),
    }
    (config.paths.results_dir / "ood_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (config.paths.results_dir / "ood_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(unknown_rows[0]))
        writer.writeheader()
        writer.writerows(unknown_rows)
    print(
        f"[ood] AUROC={summary['auroc']:.4f}, "
        f"unknown rejection={summary['unknown_rejection_rate']:.3f}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run()
