"""Reusable timing primitives for Lab 9."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TypeVar, cast

import numpy as np
import numpy.typing as npt
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from torch import nn

from lab07.src.models import TeacherCNN
from lab09.src.statistics import (
    LatencySummary,
    RuntimeComparison,
    ScalingRow,
    compare_runtimes,
    latency_summary,
    scaling_rows,
    throughput_per_second,
)

ModelT = TypeVar("ModelT", bound=nn.Module)


@dataclass(frozen=True)
class LatencyBenchmark:
    """Cold-start timing and post-warm-up latency distribution."""

    cold_start_ms: float
    samples_ms: tuple[float, ...]
    summary: LatencySummary
    cold_start_ratio: float


@dataclass(frozen=True)
class BatchBenchmarkRow:
    """Latency percentiles and throughput for one batch size."""

    batch_size: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_items_per_second: float


@dataclass(frozen=True)
class RuntimeBenchmarkResult:
    """Raw same-protocol timings for PyTorch and ONNX Runtime."""

    pytorch_samples_ms: tuple[float, ...]
    onnx_samples_ms: tuple[float, ...]
    comparison: RuntimeComparison
    provider: str


def measure_callable_latency(
    workload: Callable[[], None],
    *,
    warmup_runs: int,
    timed_runs: int,
    clock: Callable[[], float] = perf_counter,
) -> LatencyBenchmark:
    """Measure one cold call followed by warm-up and timed calls."""
    if warmup_runs < 0:
        raise ValueError("warmup_runs must not be negative")
    if timed_runs <= 0:
        raise ValueError("timed_runs must be positive")

    started = clock()
    workload()
    cold_start_ms = (clock() - started) * 1_000.0
    for _ in range(warmup_runs):
        workload()

    samples: list[float] = []
    for _ in range(timed_runs):
        started = clock()
        workload()
        samples.append((clock() - started) * 1_000.0)
    summary = latency_summary(samples)
    return LatencyBenchmark(
        cold_start_ms=cold_start_ms,
        samples_ms=tuple(samples),
        summary=summary,
        cold_start_ratio=cold_start_ms / summary.p50_ms,
    )


def load_baseline_model(
    state_path: Path,
    *,
    model_factory: Callable[[], ModelT] | None = None,
) -> ModelT | TeacherCNN:
    """Restore the FP32 baseline state saved by Lab 8."""
    if not state_path.is_file():
        raise FileNotFoundError(f"baseline state is missing: {state_path}")
    model = TeacherCNN() if model_factory is None else model_factory()
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def _model_latency(
    model: nn.Module,
    sample: torch.Tensor,
    *,
    warmup_runs: int,
    timed_runs: int,
) -> LatencyBenchmark:
    cpu_model = model.to("cpu").eval()

    def workload() -> None:
        with torch.inference_mode():
            cpu_model(sample)

    return measure_callable_latency(
        workload,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )


def benchmark_single_sample(
    model: nn.Module,
    *,
    warmup_runs: int,
    timed_runs: int,
) -> LatencyBenchmark:
    """Measure the manual's single-image Fashion-MNIST workload."""
    return _model_latency(
        model,
        torch.zeros(1, 1, 28, 28),
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )


def benchmark_batch_sizes(
    model: nn.Module,
    *,
    batch_sizes: tuple[int, ...],
    warmup_runs: int,
    timed_runs: int,
) -> tuple[BatchBenchmarkRow, ...]:
    """Measure latency percentiles and throughput across batch sizes."""
    if not batch_sizes or any(size <= 0 for size in batch_sizes):
        raise ValueError("batch sizes must be positive")
    rows: list[BatchBenchmarkRow] = []
    for batch_size in batch_sizes:
        sample = torch.zeros(batch_size, 1, 28, 28)
        result = _model_latency(
            model,
            sample,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        rows.append(
            BatchBenchmarkRow(
                batch_size=batch_size,
                p50_ms=result.summary.p50_ms,
                p95_ms=result.summary.p95_ms,
                p99_ms=result.summary.p99_ms,
                throughput_items_per_second=throughput_per_second(
                    batch_size=batch_size,
                    latency_ms=result.summary.p50_ms,
                ),
            )
        )
    return tuple(rows)


def benchmark_thread_counts(
    model: nn.Module,
    *,
    thread_counts: tuple[int, ...],
    batch_size: int,
    warmup_runs: int,
    timed_runs: int,
) -> tuple[ScalingRow, ...]:
    """Measure CPU thread speedup and restore the original thread setting."""
    if 1 not in thread_counts:
        raise ValueError("thread counts must include one thread")
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    original_threads = torch.get_num_threads()
    sample = torch.zeros(batch_size, 1, 28, 28)
    latencies: dict[int, float] = {}
    try:
        for threads in thread_counts:
            torch.set_num_threads(threads)
            result = _model_latency(
                model,
                sample,
                warmup_runs=warmup_runs,
                timed_runs=timed_runs,
            )
            latencies[threads] = result.summary.p50_ms
    finally:
        torch.set_num_threads(original_threads)
    return scaling_rows(latencies)


def benchmark_pytorch_onnx(
    model: nn.Module,
    onnx_path: Path,
    *,
    warmup_runs: int,
    timed_runs: int,
) -> RuntimeBenchmarkResult:
    """Compare PyTorch and ONNX Runtime under the same single-image protocol."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model is missing: {onnx_path}")
    sample = torch.zeros(1, 1, 28, 28)
    cpu_model = model.to("cpu").eval()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_inputs = {input_name: cast(npt.NDArray[np.float32], sample.numpy())}

    def pytorch_workload() -> None:
        with torch.inference_mode():
            cpu_model(sample)

    def onnx_workload() -> None:
        session.run(None, onnx_inputs)

    pytorch_result = measure_callable_latency(
        pytorch_workload,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )
    onnx_result = measure_callable_latency(
        onnx_workload,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )
    return RuntimeBenchmarkResult(
        pytorch_samples_ms=pytorch_result.samples_ms,
        onnx_samples_ms=onnx_result.samples_ms,
        comparison=compare_runtimes(
            pytorch_ms=pytorch_result.samples_ms,
            onnx_ms=onnx_result.samples_ms,
        ),
        provider=session.get_providers()[0],
    )
