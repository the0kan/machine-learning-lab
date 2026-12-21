import numpy as np

from project.src.baselines import evaluate_logistic_regression, evaluate_most_frequent
from project.src.data import ClipRecord


def _records_and_features() -> tuple[list[ClipRecord], np.ndarray]:
    records = []
    features = []
    for target in range(3):
        for fold in range(1, 6):
            for item in range(2):
                records.append(
                    ClipRecord(
                        filename=f"{target}-{fold}-{item}.wav",
                        fold=fold,
                        category=f"class_{target}",
                        target=target,
                    )
                )
                row = np.zeros(3, dtype=np.float32)
                row[target] = 10.0
                features.append(row)
    return records, np.stack(features)


def test_logistic_baseline_beats_most_frequent_on_separable_features() -> None:
    records, features = _records_and_features()
    folds = (1, 2, 3, 4, 5)

    dummy = evaluate_most_frequent(records, folds, classes=3)
    logistic = evaluate_logistic_regression(
        records, features, folds, classes=3, seed=42
    )

    assert np.mean([row.macro_f1 for row in dummy.folds]) < 0.2
    assert np.mean([row.macro_f1 for row in logistic.folds]) == 1.0
    assert logistic.confusion.trace() == len(records)
