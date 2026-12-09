from __future__ import annotations

import pytest

from lab09.src.statistics import (
    compare_runtimes,
    latency_summary,
    scaling_rows,
    throughput_per_second,
)


def test_latency_summary_reports_required_percentiles() -> None:
    summary = latency_summary([1.0, 2.0, 3.0, 4.0, 5.0])

    assert summary.p50_ms == pytest.approx(3.0)
    assert summary.p95_ms == pytest.approx(4.8)
    assert summary.p99_ms == pytest.approx(4.96)
    assert summary.mean_ms == pytest.approx(3.0)
    assert summary.standard_deviation_ms == pytest.approx(2.0**0.5)


def test_latency_summary_rejects_empty_or_nonpositive_samples() -> None:
    with pytest.raises(ValueError, match="at least one"):
        latency_summary([])
    with pytest.raises(ValueError, match="positive"):
        latency_summary([1.0, 0.0])


def test_throughput_converts_batch_latency_to_items_per_second() -> None:
    assert throughput_per_second(batch_size=128, latency_ms=2.0) == 64_000.0


def test_scaling_rows_compare_observed_with_ideal_speedup() -> None:
    rows = scaling_rows({1: 10.0, 2: 6.0, 4: 4.0})

    assert [row.threads for row in rows] == [1, 2, 4]
    assert rows[0].observed_speedup == pytest.approx(1.0)
    assert rows[1].observed_speedup == pytest.approx(10.0 / 6.0)
    assert rows[2].observed_speedup == pytest.approx(2.5)
    assert rows[2].ideal_speedup == pytest.approx(4.0)
    assert rows[2].parallel_efficiency == pytest.approx(0.625)


def test_runtime_comparison_checks_difference_against_run_variation() -> None:
    comparison = compare_runtimes(
        pytorch_ms=[1.0, 1.1, 0.9, 1.0],
        onnx_ms=[0.50, 0.55, 0.60, 0.55],
    )

    assert comparison.faster_runtime == "onnxruntime"
    assert comparison.median_difference_ms == pytest.approx(0.45)
    assert comparison.difference_exceeds_run_to_run_variation is True
    assert comparison.variation_threshold_ms > 0.0
