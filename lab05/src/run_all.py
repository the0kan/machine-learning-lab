"""Regenerate every Lab 5 experiment and graded evidence artifact."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from lab05.src.benchmark_framework import run_framework_benchmark
from lab05.src.train_moons import run_training_benchmark
from lab05.src.verify_gradients import save_gradient_check


def run_all(
    output_directory: Path,
    *,
    training_runs: int = 5,
    training_samples: int = 80,
    training_epochs: int = 40,
    benchmark_warmup: int = 20,
    benchmark_repeats: int = 25,
    benchmark_iterations: int = 100,
) -> dict[str, Any]:
    """Run the full reproducible Lab 5 workflow."""
    output_directory.mkdir(parents=True, exist_ok=True)
    gradient_result = save_gradient_check(output_directory / "gradient_check.json")
    training_result = run_training_benchmark(
        output_directory,
        runs=training_runs,
        n_samples=training_samples,
        epochs=training_epochs,
        learning_rate=0.1,
        seed=42,
    )
    framework_result = run_framework_benchmark(
        output_directory / "framework_benchmark.json",
        warmup=benchmark_warmup,
        repeats=benchmark_repeats,
        iterations_per_repeat=benchmark_iterations,
    )
    summary: dict[str, Any] = {
        "gradient_check_passed": gradient_result["passed"],
        "gradient_max_abs_difference": gradient_result["max_abs_difference"],
        "training_architecture": training_result["architecture"],
        "training_runs": training_result["runs"],
        "custom_median_training_seconds": training_result["engines"][
            "custom_scalar_autograd"
        ]["median_training_seconds"],
        "pytorch_median_training_seconds": training_result["engines"]["pytorch"][
            "median_training_seconds"
        ],
        "pytorch_training_speedup": training_result["pytorch_speedup_over_custom"],
        "execution_comparison": framework_result["execution"]["comparison"],
        "traced_speedup_over_eager": framework_result["execution"][
            "traced_speedup_over_eager"
        ],
        "non_contiguous_time_ratio": framework_result["tensor_layout"][
            "non_contiguous_to_contiguous_time_ratio"
        ],
    }
    (output_directory / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    """Run Lab 5 with the fixed graded settings."""
    output_directory = Path(__file__).resolve().parents[1] / "results"
    summary = run_all(output_directory)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
