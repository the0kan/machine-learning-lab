"""Model loading and variant construction for Lab 8."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import TypeAlias

import torch
from torch import nn

from lab07.src.models import CompressionCNN, StudentCNN, TeacherCNN
from lab07.src.structured import structured_prune_filters
from lab08.src.manual_quantization import symmetric_quantize
from lab08.src.quantized_models import (
    QuantizableCNN,
    calibrate,
    convert_static,
    dynamic_quantize,
    prepare_static,
)

ResultRow: TypeAlias = dict[str, str | int | float]
CalibrationBatch: TypeAlias = tuple[torch.Tensor, torch.Tensor]


def _load_checkpoint(model: CompressionCNN, path: Path) -> CompressionCNN:
    if not path.is_file():
        raise FileNotFoundError(f"required Lab 7 checkpoint is missing: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = {
        name: value
        for name, value in payload["model_state"].items()
        if name.split(".")[-1] not in {"total_ops", "total_params"}
    }
    model.load_state_dict(state)
    return model.eval()


def load_float_variants(checkpoint_dir: Path) -> dict[str, CompressionCNN]:
    """Restore the baseline, physically pruned, and distilled Lab 7 models."""
    teacher = _load_checkpoint(TeacherCNN(), checkpoint_dir / "teacher_baseline.pt")
    pruned = structured_prune_filters(deepcopy(teacher), 0.5)
    _load_checkpoint(pruned, checkpoint_dir / "structured_0.50.pt")
    distilled = _load_checkpoint(StudentCNN(), checkpoint_dir / "student_distilled.pt")
    return {"baseline": teacher, "pruned": pruned, "distilled": distilled}


def _static_variant(
    model: CompressionCNN,
    calibration_batches: Sequence[CalibrationBatch],
    *,
    backend: str,
    calibration_images: int,
) -> QuantizableCNN:
    prepared = prepare_static(
        QuantizableCNN.from_float(model),
        backend=backend,
    )
    calibrate(
        prepared,
        calibration_batches,
        image_limit=calibration_images,
    )
    return convert_static(prepared)


def build_variants(
    float_variants: Mapping[str, CompressionCNN],
    calibration_batches: Sequence[CalibrationBatch],
    *,
    backend: str,
    calibration_images: int,
) -> dict[str, nn.Module]:
    """Build the seven variants required by the Lab 8 comparison table."""
    baseline = float_variants["baseline"]
    pruned = float_variants["pruned"]
    distilled = float_variants["distilled"]
    return {
        "baseline": baseline,
        "pruned": pruned,
        "distilled": distilled,
        "dynamic_quant": dynamic_quantize(baseline, backend=backend),
        "static_quant": _static_variant(
            baseline,
            calibration_batches,
            backend=backend,
            calibration_images=calibration_images,
        ),
        "pruned_quant": _static_variant(
            pruned,
            calibration_batches,
            backend=backend,
            calibration_images=calibration_images,
        ),
        "distilled_quant": _static_variant(
            distilled,
            calibration_batches,
            backend=backend,
            calibration_images=calibration_images,
        ),
    }


def analyze_weight_tensor(
    weights: torch.Tensor,
    *,
    bits: Sequence[int],
) -> list[ResultRow]:
    """Measure reconstruction error for required bits and scaling modes."""
    rows: list[ResultRow] = []
    for bit_width in bits:
        for scaling, per_channel in (
            ("per_tensor", False),
            ("per_channel", True),
        ):
            result = symmetric_quantize(
                weights,
                bits=bit_width,
                per_channel=per_channel,
                channel_axis=0,
            )
            scale = result.scale.detach().reshape(-1)
            maximum_error = float((weights - result.reconstructed).abs().max().item())
            rows.append(
                {
                    "bits": bit_width,
                    "scaling": scaling,
                    "qmin": result.qmin,
                    "qmax": result.qmax,
                    "zero_point": result.zero_point,
                    "scale_min": float(scale.min().item()),
                    "scale_max": float(scale.max().item()),
                    "mse": result.mse,
                    "maximum_absolute_error": maximum_error,
                }
            )
    return rows
