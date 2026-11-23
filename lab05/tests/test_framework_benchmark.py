from __future__ import annotations

import json
from pathlib import Path

from lab05.src.benchmark_framework import run_framework_benchmark


def test_framework_benchmark_records_graph_execution_and_layout_evidence(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "framework_benchmark.json"

    result = run_framework_benchmark(
        output_path,
        warmup=2,
        repeats=3,
        iterations_per_repeat=2,
    )

    assert result["execution"]["comparison"] == "eager_vs_torch_jit_trace"
    assert result["execution"]["eager"]["median_seconds_per_call"] > 0.0
    assert result["execution"]["traced"]["median_seconds_per_call"] > 0.0
    assert result["autograd_graph"]["node_count"] > 0
    assert result["autograd_graph"]["root"] == "MeanBackward0"

    contiguous = result["tensor_layout"]["contiguous"]
    non_contiguous = result["tensor_layout"]["non_contiguous"]
    assert result["tensor_layout"]["operation"] == "tensor.reshape(-1)"
    assert contiguous["shape"] == non_contiguous["shape"]
    assert contiguous["dtype"] == non_contiguous["dtype"]
    assert contiguous["is_contiguous"] is True
    assert non_contiguous["is_contiguous"] is False
    assert contiguous["median_seconds_per_call"] > 0.0
    assert non_contiguous["median_seconds_per_call"] > 0.0

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved == result
