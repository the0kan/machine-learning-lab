import numpy as np
import torch

from project.src.deployment import (
    batched_logits,
    select_confidence_threshold,
    static_int8_quantize,
)
from project.src.models import CompactSoundCNN


def test_threshold_maximizes_coverage_at_target_accuracy() -> None:
    confidence = np.asarray([0.95, 0.90, 0.80, 0.70, 0.60])
    correct = np.asarray([True, True, True, False, False])

    result = select_confidence_threshold(
        confidence, correct, target_accuracy=1.0, minimum_coverage=0.40
    )

    assert result.threshold == 0.80
    assert result.coverage == 0.60
    assert result.selective_accuracy == 1.0
    assert result.target_met


def test_static_int8_model_produces_finite_logits() -> None:
    torch.manual_seed(7)
    model = CompactSoundCNN(channels=(4, 4, 8), hidden_features=8, classes=3).eval()
    calibration = torch.randn(4, 1, 16, 20)

    quantized = static_int8_quantize(model, calibration, batch_size=2)
    logits = batched_logits(quantized, calibration, batch_size=2)

    assert logits.shape == (4, 3)
    assert np.isfinite(logits).all()
