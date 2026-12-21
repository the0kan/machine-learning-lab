"""Simple baselines that the HearSafe CNN must beat."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import (  # type: ignore[import-untyped]
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from project.src.data import ClipRecord, load_waveform, split_records
from project.src.features import LogMelExtractor


@dataclass(frozen=True)
class FoldMetrics:
    model: str
    validation_fold: int
    accuracy: float
    macro_f1: float


@dataclass(frozen=True)
class BaselineEvidence:
    folds: list[FoldMetrics]
    targets: np.ndarray
    predictions: np.ndarray
    confusion: np.ndarray
    per_class_recall: np.ndarray


def summarize_log_mel(features: np.ndarray) -> np.ndarray:
    """Represent one spectrogram by per-Mel mean and standard deviation."""
    if features.ndim != 3 or features.shape[0] != 1:
        raise ValueError("features must have shape 1 x mel x time")
    values = features[0]
    return np.concatenate([values.mean(axis=1), values.std(axis=1)]).astype(np.float32)


def extract_summary_features(
    records: list[ClipRecord], audio_dir: Path, extractor: LogMelExtractor
) -> np.ndarray:
    """Extract deterministic, non-augmented features for every record."""
    rows = []
    for record in records:
        waveform = load_waveform(audio_dir / record.filename, extractor.config)
        spectrogram = extractor(waveform).detach().cpu().numpy()
        rows.append(summarize_log_mel(spectrogram))
    return np.stack(rows)


def evaluate_most_frequent(
    records: list[ClipRecord], folds: tuple[int, ...], classes: int
) -> BaselineEvidence:
    """Evaluate a training-fold-only most-frequent prediction in every fold."""
    fold_metrics: list[FoldMetrics] = []
    all_targets: list[int] = []
    all_predictions: list[int] = []
    for fold in folds:
        training, validation = split_records(records, fold)
        counts = np.bincount([record.target for record in training], minlength=classes)
        prediction = int(np.flatnonzero(counts == counts.max())[0])
        targets = np.asarray([record.target for record in validation])
        predictions = np.full_like(targets, prediction)
        fold_metrics.append(
            FoldMetrics(
                model="most_frequent",
                validation_fold=fold,
                accuracy=float(accuracy_score(targets, predictions)),
                macro_f1=float(
                    f1_score(
                        targets,
                        predictions,
                        labels=np.arange(classes),
                        average="macro",
                        zero_division=0,
                    )
                ),
            )
        )
        all_targets.extend(targets.tolist())
        all_predictions.extend(predictions.tolist())
    return _evidence(fold_metrics, all_targets, all_predictions, classes)


def evaluate_logistic_regression(
    records: list[ClipRecord],
    features: np.ndarray,
    folds: tuple[int, ...],
    classes: int,
    seed: int,
) -> BaselineEvidence:
    """Evaluate a scaled linear model under official fold cross-validation."""
    if features.shape[0] != len(records):
        raise ValueError("feature rows must align with records")
    fold_metrics: list[FoldMetrics] = []
    all_targets: list[int] = []
    all_predictions: list[int] = []
    fold_values = np.asarray([record.fold for record in records])
    targets = np.asarray([record.target for record in records])

    for fold in folds:
        train_mask = fold_values != fold
        validation_mask = fold_values == fold
        pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=seed,
                        solver="lbfgs",
                    ),
                ),
            ]
        )
        pipeline.fit(features[train_mask], targets[train_mask])
        predictions = pipeline.predict(features[validation_mask])
        validation_targets = targets[validation_mask]
        fold_metrics.append(
            FoldMetrics(
                model="logmel_logistic_regression",
                validation_fold=fold,
                accuracy=float(accuracy_score(validation_targets, predictions)),
                macro_f1=float(
                    f1_score(
                        validation_targets,
                        predictions,
                        labels=np.arange(classes),
                        average="macro",
                        zero_division=0,
                    )
                ),
            )
        )
        all_targets.extend(validation_targets.tolist())
        all_predictions.extend(predictions.tolist())
    return _evidence(fold_metrics, all_targets, all_predictions, classes)


def _evidence(
    fold_metrics: list[FoldMetrics],
    targets: list[int],
    predictions: list[int],
    classes: int,
) -> BaselineEvidence:
    target_array = np.asarray(targets)
    prediction_array = np.asarray(predictions)
    labels = np.arange(classes)
    return BaselineEvidence(
        folds=fold_metrics,
        targets=target_array,
        predictions=prediction_array,
        confusion=confusion_matrix(target_array, prediction_array, labels=labels),
        per_class_recall=recall_score(
            target_array,
            prediction_array,
            labels=labels,
            average=None,
            zero_division=0,
        ),
    )
