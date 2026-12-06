"""ONNX export, numerical agreement, and runtime benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import cast

import numpy as np
import numpy.typing as npt
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn


@dataclass(frozen=True)
class OnnxValidationResult:
    """Evidence that an ONNX graph matches its PyTorch source."""

    maximum_absolute_error: float
    output_shape: tuple[int, ...]
    latency_ms: float
    size_bytes: int
    opset: int
    provider: str


def export_and_validate(
    model: nn.Module,
    output_path: Path,
    sample: torch.Tensor,
    *,
    warmup_runs: int,
    timed_runs: int,
    opset: int = 17,
) -> OnnxValidationResult:
    """Export a float model and compare ONNX Runtime with PyTorch output."""
    if warmup_runs < 0 or timed_runs <= 0:
        raise ValueError("benchmark repetitions must be valid")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = model.to("cpu").eval()
    cpu_sample = sample.detach().to("cpu")
    torch.onnx.export(
        cpu_model,
        cpu_sample,
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
    )

    session = ort.InferenceSession(
        str(output_path),
        providers=["CPUExecutionProvider"],
    )
    ort_inputs = {"images": cpu_sample.numpy()}
    with torch.inference_mode():
        pytorch_output = cpu_model(cpu_sample).detach().numpy()
    onnx_output = cast(npt.NDArray[np.float32], session.run(["logits"], ort_inputs)[0])
    maximum_error = float(np.max(np.abs(pytorch_output - onnx_output)))

    for _ in range(warmup_runs):
        session.run(["logits"], ort_inputs)
    timings: list[float] = []
    for _ in range(timed_runs):
        started = perf_counter()
        session.run(["logits"], ort_inputs)
        timings.append((perf_counter() - started) * 1000.0)

    return OnnxValidationResult(
        maximum_absolute_error=maximum_error,
        output_shape=tuple(int(value) for value in onnx_output.shape),
        latency_ms=median(timings),
        size_bytes=output_path.stat().st_size,
        opset=opset,
        provider=session.get_providers()[0],
    )
