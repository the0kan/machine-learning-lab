"""Prediction, top-k evidence, and timeline inference for HearSafe audio."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from project.src.config import HearSafeConfig, load_config
from project.src.data import load_waveform_unbounded, pad_or_crop_waveform
from project.src.features import LogMelExtractor
from project.src.yamnet import merge_scores, yamnet_scores


@dataclass(frozen=True)
class PredictionRuntime:
    config: HearSafeConfig
    model: Any
    extractor: LogMelExtractor
    model_name: str
    threshold: float
    threshold_source: str
    training_scope: str


def _select_demo_threshold(
    selective_threshold: float, ood_summary_path: Path
) -> tuple[float, str]:
    """Prefer the explicit balanced open-set calibration for the demo."""
    if ood_summary_path.is_file():
        ood_summary = json.loads(ood_summary_path.read_text(encoding="utf-8"))
        return (
            float(ood_summary["threshold"]),
            "balanced held-out unknown-sound calibration",
        )
    return selective_threshold, "known-class selective accuracy"


@lru_cache(maxsize=2)
def load_runtime(
    config_path: Path = Path("project/config.yaml"),
    summary_path: Path = Path("project/results/deployment_summary.json"),
    final_summary_path: Path = Path("project/results/final_model_summary.json"),
    ood_summary_path: Path = Path("project/results/ood_summary.json"),
) -> PredictionRuntime:
    """Load and cache the deployment model and immutable inference metadata."""
    config = load_config(config_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model_name = str(summary["recommended_model"])
    if final_summary_path.is_file():
        final_summary = json.loads(final_summary_path.read_text(encoding="utf-8"))
        artifact = Path(final_summary["recommended_artifact"])
        training_scope = str(final_summary["training_scope"])
    else:
        artifact = Path(summary[model_name]["artifact"])
        training_scope = "representative_cross_validation_fold"
    if model_name == "int8":
        if "qnnpack" not in torch.backends.quantized.supported_engines:
            raise RuntimeError("this PyTorch build cannot run the INT8 artifact")
        torch.backends.quantized.engine = "qnnpack"
    selective_threshold = float(
        summary["confidence_thresholds"][model_name]["threshold"]
    )
    threshold, threshold_source = _select_demo_threshold(
        selective_threshold, ood_summary_path
    )
    return PredictionRuntime(
        config=config,
        model=torch.jit.load(str(artifact), map_location="cpu").eval(),
        extractor=LogMelExtractor(config.audio).eval(),
        model_name=model_name,
        threshold=threshold,
        threshold_source=threshold_source,
        training_scope=training_scope,
    )


def _windows(
    waveform: torch.Tensor,
    runtime: PredictionRuntime,
    *,
    stride_seconds: float = 2.5,
    maximum_seconds: float = 60.0,
) -> list[tuple[float, torch.Tensor]]:
    sample_rate = runtime.config.audio.sample_rate
    window_samples = round(runtime.config.audio.duration_seconds * sample_rate)
    stride_samples = max(1, round(stride_seconds * sample_rate))
    limited = waveform[: round(maximum_seconds * sample_rate)]
    if limited.numel() <= window_samples:
        return [(0.0, pad_or_crop_waveform(limited, runtime.config.audio))]
    starts = list(range(0, limited.numel() - window_samples + 1, stride_samples))
    final_start = limited.numel() - window_samples
    if starts[-1] != final_start:
        starts.append(final_start)
    return [
        (start / sample_rate, limited[start : start + window_samples])
        for start in starts
    ]


def _top_predictions(
    probabilities: torch.Tensor, classes: tuple[str, ...], count: int = 3
) -> list[dict[str, float | str]]:
    values, indices = probabilities.topk(min(count, len(classes)))
    return [
        {"label": classes[int(index)], "confidence": float(value)}
        for value, index in zip(values, indices, strict=True)
    ]


def _spectrogram_evidence(feature: torch.Tensor, hop_seconds: float) -> dict[str, Any]:
    matrix = feature.squeeze(0).detach().cpu()
    image = ((matrix.clamp(-3.0, 3.0) + 3.0) * (255.0 / 6.0)).to(torch.uint8)
    frame_scores = torch.softmax(matrix.mean(dim=0), dim=0)
    salient_frame = int(frame_scores.argmax().item())
    return {
        "height": int(image.shape[0]),
        "width": int(image.shape[1]),
        "values": image.flatten().tolist(),
        "salient_time_seconds": salient_frame * hop_seconds,
        "note": "Energy-based evidence view; not a causal explanation.",
    }


def predict_wav(
    wav_path: Path,
    *,
    hybrid: bool = True,
    config_path: Path = Path("project/config.yaml"),
    summary_path: Path = Path("project/results/deployment_summary.json"),
    final_summary_path: Path = Path("project/results/final_model_summary.json"),
    ood_summary_path: Path = Path("project/results/ood_summary.json"),
) -> dict[str, Any]:
    """Classify short or long WAV audio and return calibrated evidence."""
    runtime = load_runtime(
        config_path, summary_path, final_summary_path, ood_summary_path
    )
    waveform = load_waveform_unbounded(wav_path, runtime.config.audio)
    duration_seconds = waveform.numel() / runtime.config.audio.sample_rate
    windows = _windows(waveform, runtime)
    start = time.perf_counter_ns()
    features: list[torch.Tensor] = []
    probabilities: list[torch.Tensor] = []
    with torch.inference_mode():
        for _, window in windows:
            feature = runtime.extractor(window)
            features.append(feature)
            logits = runtime.model(feature.unsqueeze(0))
            probabilities.append(torch.softmax(logits, dim=1).squeeze(0))
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6

    stacked = torch.stack(probabilities)
    compact_aggregate = stacked.mean(dim=0)
    overlaps: list[dict[str, Any]] = []
    rate = runtime.config.audio.sample_rate
    auxiliary_scores = (
        yamnet_scores(waveform[: 60 * rate], rate, overlaps=overlaps) if hybrid else {}
    )
    aggregate, inference_source = merge_scores(
        compact_aggregate, runtime.config.classes, auxiliary_scores
    )
    confidence, prediction = aggregate.max(dim=0)
    confidence_value = float(confidence.item())
    category = runtime.config.classes[int(prediction.item())]
    accepted = confidence_value >= runtime.threshold
    selected_index = int(stacked.max(dim=1).values.argmax().item())
    hop_seconds = runtime.config.audio.hop_length / runtime.config.audio.sample_rate

    timeline = []
    for (window_start, _), window_probabilities in zip(
        windows, probabilities, strict=True
    ):
        window_confidence, window_prediction = window_probabilities.max(dim=0)
        window_confidence_value = float(window_confidence.item())
        window_category = runtime.config.classes[int(window_prediction.item())]
        timeline.append(
            {
                "start_seconds": window_start,
                "end_seconds": min(
                    duration_seconds,
                    window_start + runtime.config.audio.duration_seconds,
                ),
                "label": (
                    window_category
                    if window_confidence_value >= runtime.threshold
                    else "unknown_sound"
                ),
                "predicted_class": window_category,
                "confidence": window_confidence_value,
            }
        )

    if len(timeline) == 1:
        timeline[0]["label"] = category if accepted else "unknown_sound"
        timeline[0]["predicted_class"] = category
        timeline[0]["confidence"] = confidence_value

    return {
        "overlaps": overlaps,
        "hybrid_active": bool(auxiliary_scores),
        "label": category if accepted else "unknown_sound",
        "predicted_class": category,
        "confidence": confidence_value,
        "confidence_threshold": runtime.threshold,
        "threshold_source": runtime.threshold_source,
        "unknown_score": 1.0 - confidence_value,
        "accepted": accepted,
        "top_predictions": _top_predictions(aggregate, runtime.config.classes, count=3),
        "timeline": timeline,
        "duration_seconds": duration_seconds,
        "analyzed_duration_seconds": min(duration_seconds, 60.0),
        "spectrogram": _spectrogram_evidence(features[selected_index], hop_seconds),
        "model": runtime.model_name,
        "inference_source": inference_source,
        "auxiliary_scores": _top_predictions(
            torch.tensor(
                [auxiliary_scores.get(label, 0.0) for label in runtime.config.classes]
            ),
            runtime.config.classes,
            count=3,
        ),
        "training_scope": runtime.training_scope,
        "preprocessing_and_inference_ms": elapsed_ms,
        "warning": "Educational classifier; not a certified safety system.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="path to a WAV recording")
    arguments = parser.parse_args()
    print(json.dumps(predict_wav(arguments.wav), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
