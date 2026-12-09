from __future__ import annotations

import pytest

from lab09.src.roofline import (
    benchmark_roofline,
    elementwise_bytes,
    elementwise_flops,
    matmul_bytes,
    matmul_flops,
    roofline_bound,
)


def test_roofline_operation_counts_match_manual_formulas() -> None:
    assert matmul_flops(128) == 2 * 128**3
    assert matmul_bytes(128) == 3 * 4 * 128**2
    assert elementwise_flops(1_000) == 1_000
    assert elementwise_bytes(1_000) == 3 * 4 * 1_000


def test_roofline_bound_uses_machine_balance() -> None:
    assert (
        roofline_bound(
            arithmetic_intensity=0.1,
            peak_flops_per_second=1_000.0,
            peak_bandwidth_bytes_per_second=100.0,
        )
        == "memory-bound"
    )
    assert (
        roofline_bound(
            arithmetic_intensity=20.0,
            peak_flops_per_second=1_000.0,
            peak_bandwidth_bytes_per_second=100.0,
        )
        == "compute-bound"
    )


def test_roofline_helpers_reject_invalid_sizes() -> None:
    with pytest.raises(ValueError, match="positive"):
        matmul_flops(0)
    with pytest.raises(ValueError, match="positive"):
        elementwise_bytes(-1)


def test_roofline_benchmark_reports_both_workload_types() -> None:
    rows = benchmark_roofline(
        matrix_sizes=(16,),
        warmup_runs=0,
        timed_runs=1,
        published_memory_bandwidth_gbps=273.0,
    )

    assert [row.workload for row in rows] == ["matrix_multiply", "elementwise_add"]
    assert all(row.median_time_ms > 0.0 for row in rows)
    assert all(row.achieved_gflops > 0.0 for row in rows)
    assert all(row.achieved_bandwidth_gbps > 0.0 for row in rows)
    assert {row.bound for row in rows} <= {"compute-bound", "memory-bound"}
