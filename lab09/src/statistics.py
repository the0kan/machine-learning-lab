"""Robust summaries used by the controlled benchmark protocol."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean, median, pstdev

import numpy as np


@dataclass(frozen=True)
class LatencySummary:
    """Required latency percentiles and dispersion in milliseconds."""

    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    standard_deviation_ms: float


@dataclass(frozen=True)
class ScalingRow:
    """Observed and ideal speedup for one CPU thread count."""

    threads: int
    latency_ms: float
    observed_speedup: float
    ideal_speedup: float
    parallel_efficiency: float


@dataclass(frozen=True)
class RuntimeComparison:
    """Statistically honest comparison between two runtime distributions."""

    pytorch_median_ms: float
    onnx_median_ms: float
    median_difference_ms: float
    variation_threshold_ms: float
    difference_exceeds_run_to_run_variation: bool
    faster_runtime: str


def _positive_samples(samples_ms: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in samples_ms)
    if not values:
        raise ValueError("at least one latency sample is required")
    if any(value <= 0.0 for value in values):
        raise ValueError("latency samples must be positive")
    return values


def latency_summary(samples_ms: Sequence[float]) -> LatencySummary:
    """Calculate p50, p95, p99, mean, and population standard deviation."""
    values = _positive_samples(samples_ms)
    return LatencySummary(
        p50_ms=float(np.percentile(values, 50)),
        p95_ms=float(np.percentile(values, 95)),
        p99_ms=float(np.percentile(values, 99)),
        mean_ms=mean(values),
        standard_deviation_ms=pstdev(values),
    )


def throughput_per_second(*, batch_size: int, latency_ms: float) -> float:
    """Convert one batch latency into processed items per second."""
    if batch_size <= 0 or latency_ms <= 0.0:
        raise ValueError("batch size and latency must be positive")
    return batch_size * 1_000.0 / latency_ms


def scaling_rows(thread_latency_ms: dict[int, float]) -> tuple[ScalingRow, ...]:
    """Compare measured thread scaling with ideal linear speedup."""
    if 1 not in thread_latency_ms:
        raise ValueError("thread scaling requires a one-thread baseline")
    if any(
        threads <= 0 or latency <= 0.0 for threads, latency in thread_latency_ms.items()
    ):
        raise ValueError("thread counts and latencies must be positive")
    baseline = thread_latency_ms[1]
    rows: list[ScalingRow] = []
    for threads, latency in sorted(thread_latency_ms.items()):
        observed = baseline / latency
        rows.append(
            ScalingRow(
                threads=threads,
                latency_ms=latency,
                observed_speedup=observed,
                ideal_speedup=float(threads),
                parallel_efficiency=observed / threads,
            )
        )
    return tuple(rows)


def compare_runtimes(
    *,
    pytorch_ms: Sequence[float],
    onnx_ms: Sequence[float],
) -> RuntimeComparison:
    """Compare median gap against the larger population standard deviation."""
    pytorch = _positive_samples(pytorch_ms)
    onnx = _positive_samples(onnx_ms)
    pytorch_median = median(pytorch)
    onnx_median = median(onnx)
    difference = abs(pytorch_median - onnx_median)
    variation = max(pstdev(pytorch), pstdev(onnx))
    return RuntimeComparison(
        pytorch_median_ms=pytorch_median,
        onnx_median_ms=onnx_median,
        median_difference_ms=difference,
        variation_threshold_ms=variation,
        difference_exceeds_run_to_run_variation=difference > variation,
        faster_runtime="pytorch" if pytorch_median < onnx_median else "onnxruntime",
    )
