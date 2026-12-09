"""Operation-count and roofline classification helpers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch

from lab09.src.benchmarks import measure_callable_latency


@dataclass(frozen=True)
class RooflineRow:
    """Measured roofline coordinates for one workload and size."""

    workload: str
    size: int
    median_time_ms: float
    operations: int
    bytes_moved: int
    arithmetic_intensity: float
    achieved_gflops: float
    achieved_bandwidth_gbps: float
    bound: str


def _matmul_workload(
    left: torch.Tensor, right: torch.Tensor, output: torch.Tensor
) -> None:
    torch.mm(left, right, out=output)


def _add_workload(
    left: torch.Tensor, right: torch.Tensor, output: torch.Tensor
) -> None:
    torch.add(left, right, out=output)


def _positive(value: int) -> int:
    if value <= 0:
        raise ValueError("size must be positive")
    return value


def matmul_flops(size: int) -> int:
    """Return the manual's FLOP count for square matrix multiplication."""
    n = _positive(size)
    return 2 * n**3


def matmul_bytes(size: int, *, bytes_per_element: int = 4) -> int:
    """Count two input matrices and one output matrix."""
    n = _positive(size)
    element_bytes = _positive(bytes_per_element)
    return 3 * element_bytes * n**2


def elementwise_flops(elements: int) -> int:
    """Count one floating-point addition per output element."""
    return _positive(elements)


def elementwise_bytes(elements: int, *, bytes_per_element: int = 4) -> int:
    """Count two reads and one write for element-wise addition."""
    count = _positive(elements)
    element_bytes = _positive(bytes_per_element)
    return 3 * element_bytes * count


def roofline_bound(
    *,
    arithmetic_intensity: float,
    peak_flops_per_second: float,
    peak_bandwidth_bytes_per_second: float,
) -> str:
    """Classify a workload using the roofline ridge point."""
    if (
        min(
            arithmetic_intensity, peak_flops_per_second, peak_bandwidth_bytes_per_second
        )
        <= 0
    ):
        raise ValueError("roofline inputs must be positive")
    ridge_point = peak_flops_per_second / peak_bandwidth_bytes_per_second
    return "compute-bound" if arithmetic_intensity >= ridge_point else "memory-bound"


def benchmark_roofline(
    *,
    matrix_sizes: tuple[int, ...],
    warmup_runs: int,
    timed_runs: int,
    published_memory_bandwidth_gbps: float,
) -> tuple[RooflineRow, ...]:
    """Time square matmul and element-wise addition for roofline evidence."""
    if not matrix_sizes or any(size <= 0 for size in matrix_sizes):
        raise ValueError("matrix sizes must be positive")
    if published_memory_bandwidth_gbps <= 0.0:
        raise ValueError("published memory bandwidth must be positive")

    measurements: list[dict[str, int | float | str]] = []
    for size in matrix_sizes:
        left = torch.randn(size, size, dtype=torch.float32)
        right = torch.randn(size, size, dtype=torch.float32)
        output = torch.empty_like(left)

        matmul_result = measure_callable_latency(
            partial(_matmul_workload, left, right, output),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        measurements.append(
            {
                "workload": "matrix_multiply",
                "size": size,
                "median_time_ms": matmul_result.summary.p50_ms,
                "operations": matmul_flops(size),
                "bytes_moved": matmul_bytes(size),
            }
        )

        add_result = measure_callable_latency(
            partial(_add_workload, left, right, output),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        measurements.append(
            {
                "workload": "elementwise_add",
                "size": size,
                "median_time_ms": add_result.summary.p50_ms,
                "operations": elementwise_flops(size**2),
                "bytes_moved": elementwise_bytes(size**2),
            }
        )

    measured_gflops = [
        float(row["operations"]) / (float(row["median_time_ms"]) / 1_000.0) / 1e9
        for row in measurements
    ]
    empirical_peak_flops = max(measured_gflops) * 1e9
    published_bandwidth = published_memory_bandwidth_gbps * 1e9
    rows: list[RooflineRow] = []
    for measurement, achieved_gflops in zip(measurements, measured_gflops, strict=True):
        elapsed_seconds = float(measurement["median_time_ms"]) / 1_000.0
        operations = int(measurement["operations"])
        bytes_moved = int(measurement["bytes_moved"])
        intensity = operations / bytes_moved
        rows.append(
            RooflineRow(
                workload=str(measurement["workload"]),
                size=int(measurement["size"]),
                median_time_ms=float(measurement["median_time_ms"]),
                operations=operations,
                bytes_moved=bytes_moved,
                arithmetic_intensity=intensity,
                achieved_gflops=achieved_gflops,
                achieved_bandwidth_gbps=bytes_moved / elapsed_seconds / 1e9,
                bound=roofline_bound(
                    arithmetic_intensity=intensity,
                    peak_flops_per_second=empirical_peak_flops,
                    peak_bandwidth_bytes_per_second=published_bandwidth,
                ),
            )
        )
    return tuple(rows)
