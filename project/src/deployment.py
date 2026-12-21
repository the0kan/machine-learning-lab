"""Deployment evaluation helpers for confidence, INT8, and CPU latency."""

from __future__ import annotations

import copy
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import nn

from project.src.config import HearSafeConfig
from project.src.features import LogMelExtractor
from project.src.models import CompactSoundCNN


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    coverage: float
    selective_accuracy: float
    target_accuracy: float
    target_met: bool


@dataclass(frozen=True)
class LatencySummary:
    model_median_ms: float
    model_p95_ms: float
    preprocessing_and_model_median_ms: float
    preprocessing_and_model_p95_ms: float


def build_model(config: HearSafeConfig) -> CompactSoundCNN:
    return CompactSoundCNN(
        channels=config.model.channels,
        hidden_features=config.model.hidden_features,
        dropout=config.model.dropout,
        classes=len(config.classes),
    )


def load_fp32_model(config: HearSafeConfig, checkpoint: Path) -> CompactSoundCNN:
    model = build_model(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(cast(dict[str, torch.Tensor], state))
    return model.eval()


def static_int8_quantize(
    model: CompactSoundCNN,
    calibration_features: np.ndarray | torch.Tensor,
    *,
    batch_size: int = 16,
) -> nn.Module:
    """Calibrate and convert a copy of the CNN using QNNPACK static INT8."""
    if "qnnpack" not in torch.backends.quantized.supported_engines:
        raise RuntimeError("this PyTorch build does not provide QNNPACK")
    torch.backends.quantized.engine = "qnnpack"
    quantized = copy.deepcopy(model).cpu().eval()
    quantized.fuse_for_quantization()
    quantized.qconfig = torch.ao.quantization.get_default_qconfig("qnnpack")
    torch.ao.quantization.prepare(quantized, inplace=True)
    calibration = torch.as_tensor(calibration_features, dtype=torch.float32)
    if not len(calibration):
        raise ValueError("calibration_features cannot be empty")
    with torch.inference_mode():
        for start in range(0, len(calibration), batch_size):
            quantized(calibration[start : start + batch_size])
    torch.ao.quantization.convert(quantized, inplace=True)
    return quantized.eval()


def batched_logits(
    model: nn.Module, features: np.ndarray | torch.Tensor, *, batch_size: int = 32
) -> np.ndarray:
    tensor = torch.as_tensor(features, dtype=torch.float32)
    rows: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(tensor), batch_size):
            logits = model(tensor[start : start + batch_size])
            rows.append(logits.detach().cpu().numpy())
    return np.concatenate(rows).astype(np.float32, copy=False)


def confidence_and_predictions(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tensor = torch.from_numpy(logits)
    probabilities = torch.softmax(tensor, dim=1)
    confidence, predictions = probabilities.max(dim=1)
    return confidence.numpy(), predictions.numpy()


def select_confidence_threshold(
    confidences: np.ndarray,
    correct: np.ndarray,
    *,
    target_accuracy: float = 0.90,
    minimum_coverage: float = 0.50,
) -> ThresholdSelection:
    """Select maximum coverage meeting a selective-accuracy target."""
    confidence_values = np.asarray(confidences, dtype=np.float64)
    correctness = np.asarray(correct, dtype=bool)
    if confidence_values.ndim != 1 or len(confidence_values) != len(correctness):
        raise ValueError("confidences and correct must be equal-length vectors")
    if not len(confidence_values):
        raise ValueError("confidence vectors cannot be empty")
    if not np.isfinite(confidence_values).all():
        raise ValueError("confidences must be finite")
    if not 0.0 < target_accuracy <= 1.0 or not 0.0 < minimum_coverage <= 1.0:
        raise ValueError("accuracy and coverage targets must be in (0, 1]")

    candidates = np.unique(np.concatenate(([0.0], confidence_values)))
    rows: list[tuple[float, float, float]] = []
    for threshold in candidates:
        accepted = confidence_values >= threshold
        coverage = float(accepted.mean())
        if accepted.any():
            accuracy = float(correctness[accepted].mean())
            rows.append((float(threshold), coverage, accuracy))

    feasible = [
        row for row in rows if row[1] >= minimum_coverage and row[2] >= target_accuracy
    ]
    if feasible:
        threshold, coverage, accuracy = max(feasible, key=lambda row: (row[1], -row[0]))
        met = True
    else:
        eligible = [row for row in rows if row[1] >= minimum_coverage]
        threshold, coverage, accuracy = max(
            eligible, key=lambda row: (row[2], row[1], -row[0])
        )
        met = False
    return ThresholdSelection(
        threshold=threshold,
        coverage=coverage,
        selective_accuracy=accuracy,
        target_accuracy=target_accuracy,
        target_met=met,
    )


def serialized_size_bytes(model: nn.Module) -> int:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell()


def _percentile_ms(samples_ns: list[int], percentile: float) -> float:
    return (
        float(np.percentile(np.asarray(samples_ns, dtype=np.float64), percentile)) / 1e6
    )


def benchmark_latency(
    model: nn.Module,
    extractor: LogMelExtractor,
    waveform: torch.Tensor,
    *,
    warmup: int = 20,
    iterations: int = 100,
) -> LatencySummary:
    """Measure warmed single-thread batch-one CPU inference."""
    if warmup < 1 or iterations < 1:
        raise ValueError("warmup and iterations must be positive")
    model = model.cpu().eval()
    extractor = extractor.cpu().eval()
    feature = extractor(waveform).unsqueeze(0)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            for _ in range(warmup):
                model(feature)
                model(extractor(waveform).unsqueeze(0))
            model_times: list[int] = []
            pipeline_times: list[int] = []
            for _ in range(iterations):
                start = time.perf_counter_ns()
                model(feature)
                model_times.append(time.perf_counter_ns() - start)
                start = time.perf_counter_ns()
                model(extractor(waveform).unsqueeze(0))
                pipeline_times.append(time.perf_counter_ns() - start)
    finally:
        torch.set_num_threads(previous_threads)
    return LatencySummary(
        model_median_ms=_percentile_ms(model_times, 50),
        model_p95_ms=_percentile_ms(model_times, 95),
        preprocessing_and_model_median_ms=_percentile_ms(pipeline_times, 50),
        preprocessing_and_model_p95_ms=_percentile_ms(pipeline_times, 95),
    )
