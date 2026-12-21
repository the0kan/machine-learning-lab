import numpy as np
import pytest
import torch

from project.src.predict import _select_demo_threshold, _top_predictions
from project.src.run_ood_evaluation import _select_ood_threshold


def test_top_predictions_are_ranked_and_labeled() -> None:
    probabilities = torch.tensor([0.05, 0.60, 0.25, 0.10])

    rows = _top_predictions(probabilities, ("a", "b", "c", "d"), count=3)

    assert [row["label"] for row in rows] == ["b", "c", "d"]
    assert rows[0]["confidence"] == pytest.approx(0.60)


def test_ood_threshold_balances_known_coverage_and_unknown_rejection() -> None:
    known = np.asarray([0.90, 0.80, 0.70, 0.60])
    unknown = np.asarray([0.10, 0.20, 0.30, 0.40])

    result = _select_ood_threshold(known, unknown)

    assert result["known_coverage"] == 1.0
    assert result["unknown_rejection_rate"] == 1.0
    assert result["threshold"] > 0.40


def test_runtime_prefers_explicit_ood_calibration(tmp_path) -> None:
    ood = tmp_path / "ood.json"
    ood.write_text('{"threshold":0.42}', encoding="utf-8")
    threshold, source = _select_demo_threshold(0.57, ood)
    assert threshold == pytest.approx(0.42)
    assert source == "balanced held-out unknown-sound calibration"
