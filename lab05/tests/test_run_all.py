from __future__ import annotations

from pathlib import Path

from lab05.src.run_all import run_all


def test_run_all_regenerates_every_required_artifact(tmp_path: Path) -> None:
    summary = run_all(
        tmp_path,
        training_runs=1,
        training_samples=20,
        training_epochs=2,
        benchmark_warmup=1,
        benchmark_repeats=2,
        benchmark_iterations=2,
    )

    expected_files = {
        "gradient_check.json",
        "moons_training_runs.csv",
        "moons_summary.json",
        "framework_benchmark.json",
        "run_summary.json",
    }
    assert expected_files == {path.name for path in tmp_path.iterdir()}
    assert summary["gradient_check_passed"] is True
    assert summary["training_architecture"] == "2 -> 8 -> 1"
    assert summary["execution_comparison"] == "eager_vs_torch_jit_trace"
