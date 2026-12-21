"""Generate dummy and log-Mel logistic-regression evidence."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns  # type: ignore[import-untyped]

from project.src.baselines import (
    BaselineEvidence,
    evaluate_logistic_regression,
    evaluate_most_frequent,
    extract_summary_features,
)
from project.src.config import load_config
from project.src.data import audit_subset, load_subset_records
from project.src.features import LogMelExtractor


def _summary(evidence: BaselineEvidence) -> dict[str, float]:
    accuracies = np.asarray([row.accuracy for row in evidence.folds])
    macro_f1 = np.asarray([row.macro_f1 for row in evidence.folds])
    return {
        "accuracy_mean": float(accuracies.mean()),
        "accuracy_population_std": float(accuracies.std()),
        "macro_f1_mean": float(macro_f1.mean()),
        "macro_f1_population_std": float(macro_f1.std()),
    }


def run(config_path: Path = Path("project/config.yaml")) -> None:
    config = load_config(config_path)
    records = load_subset_records(config.paths.metadata_csv, config.classes)
    audit_subset(records, config.classes)
    config.paths.results_dir.mkdir(parents=True, exist_ok=True)

    extractor = LogMelExtractor(config.audio).eval()
    features = extract_summary_features(records, config.paths.audio_dir, extractor)
    np.savez_compressed(
        config.paths.results_dir / "logmel_summary_features.npz",
        features=features,
        filenames=np.asarray([record.filename for record in records]),
        folds=np.asarray([record.fold for record in records]),
        targets=np.asarray([record.target for record in records]),
    )

    dummy = evaluate_most_frequent(
        records, config.training.folds, classes=len(config.classes)
    )
    logistic = evaluate_logistic_regression(
        records,
        features,
        config.training.folds,
        classes=len(config.classes),
        seed=config.seed,
    )
    evidence = [dummy, logistic]

    with (config.paths.results_dir / "baseline_folds.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fold_writer = csv.DictWriter(
            handle, fieldnames=["model", "validation_fold", "accuracy", "macro_f1"]
        )
        fold_writer.writeheader()
        for result in evidence:
            fold_writer.writerows(asdict(row) for row in result.folds)

    dummy_summary = _summary(dummy)
    logistic_summary = _summary(logistic)
    summary: dict[str, object] = {
        "most_frequent": dummy_summary,
        "logmel_logistic_regression": logistic_summary,
        "classes": list(config.classes),
        "feature_dimension": int(features.shape[1]),
    }
    (config.paths.results_dir / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    np.savetxt(
        config.paths.results_dir / "baseline_confusion_matrix.csv",
        logistic.confusion,
        delimiter=",",
        fmt="%d",
        header=",".join(config.classes),
        comments="",
    )
    with (config.paths.results_dir / "baseline_per_class_recall.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        recall_writer = csv.writer(handle)
        recall_writer.writerow(["category", "recall"])
        recall_writer.writerows(
            zip(config.classes, logistic.per_class_recall, strict=True)
        )

    figure, axis = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        logistic.confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=config.classes,
        yticklabels=config.classes,
        ax=axis,
    )
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Five-fold Log-Mel Logistic Baseline")
    figure.tight_layout()
    figure.savefig(config.paths.results_dir / "baseline_confusion_matrix.png", dpi=160)
    plt.close(figure)

    print(
        "[baseline] logistic macro-F1 "
        f"{logistic_summary['macro_f1_mean']:.4f} "
        f"versus dummy {dummy_summary['macro_f1_mean']:.4f}"
    )


if __name__ == "__main__":
    run()
