from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from lab07.src.models import StudentCNN
from lab09.src.benchmarks import (
    benchmark_batch_sizes,
    benchmark_pytorch_onnx,
    benchmark_thread_counts,
    load_baseline_model,
    measure_callable_latency,
)


def test_measure_callable_latency_separates_cold_start_and_timed_runs() -> None:
    clock_values: Iterator[float] = iter([0.0, 0.003, 1.0, 1.001, 2.0, 2.002])
    calls = 0

    def clock() -> float:
        return next(clock_values)

    def workload() -> None:
        nonlocal calls
        calls += 1

    result = measure_callable_latency(
        workload,
        warmup_runs=2,
        timed_runs=2,
        clock=clock,
    )

    assert calls == 5
    assert result.cold_start_ms == pytest.approx(3.0)
    assert result.samples_ms == pytest.approx((1.0, 2.0))
    assert result.summary.p50_ms == pytest.approx(1.5)
    assert result.cold_start_ratio == pytest.approx(2.0)


def test_measure_callable_latency_validates_repetitions() -> None:
    with pytest.raises(ValueError, match="warmup"):
        measure_callable_latency(lambda: None, warmup_runs=-1, timed_runs=1)
    with pytest.raises(ValueError, match="timed"):
        measure_callable_latency(lambda: None, warmup_runs=0, timed_runs=0)


def test_load_baseline_model_restores_lab8_state_dict(tmp_path: Path) -> None:
    model = StudentCNN().eval()
    state_path = tmp_path / "baseline.pt"
    torch.save(model.state_dict(), state_path)

    restored = load_baseline_model(state_path, model_factory=StudentCNN)

    assert restored.training is False
    assert torch.equal(restored.fc2.weight, model.fc2.weight)


def test_batch_benchmark_reports_percentiles_and_throughput() -> None:
    rows = benchmark_batch_sizes(
        StudentCNN().eval(),
        batch_sizes=(1, 4),
        warmup_runs=0,
        timed_runs=2,
    )

    assert [row.batch_size for row in rows] == [1, 4]
    assert all(row.p50_ms > 0.0 for row in rows)
    assert all(row.p95_ms >= row.p50_ms for row in rows)
    assert all(row.throughput_items_per_second > 0.0 for row in rows)


def test_thread_benchmark_restores_original_thread_count() -> None:
    original_threads = torch.get_num_threads()

    rows = benchmark_thread_counts(
        StudentCNN().eval(),
        thread_counts=(1, 2),
        batch_size=4,
        warmup_runs=0,
        timed_runs=1,
    )

    assert torch.get_num_threads() == original_threads
    assert [row.threads for row in rows] == [1, 2]
    assert rows[0].observed_speedup == pytest.approx(1.0)
    assert all(row.latency_ms > 0.0 for row in rows)


def test_pytorch_onnx_benchmark_uses_same_single_sample_protocol() -> None:
    model = StudentCNN().eval()
    onnx_path = Path("lab08/artifacts/baseline.onnx")

    result = benchmark_pytorch_onnx(
        model,
        onnx_path,
        warmup_runs=0,
        timed_runs=2,
    )

    assert len(result.pytorch_samples_ms) == 2
    assert len(result.onnx_samples_ms) == 2
    assert result.provider == "CPUExecutionProvider"
    assert result.comparison.faster_runtime in {"pytorch", "onnxruntime"}
