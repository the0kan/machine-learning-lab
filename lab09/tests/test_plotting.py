from pathlib import Path

import pandas as pd

from lab09.src.plotting import generate_plots


def test_generate_plots_writes_required_evidence(tmp_path: Path) -> None:
    pd.DataFrame({"latency_ms": [1.0, 1.1, 1.2]}).to_csv(
        tmp_path / "latency_samples.csv", index=False
    )
    pd.DataFrame(
        {
            "batch_size": [1, 2],
            "throughput_items_per_second": [100.0, 180.0],
        }
    ).to_csv(tmp_path / "batch_throughput.csv", index=False)
    pd.DataFrame(
        {
            "threads": [1, 2],
            "observed_speedup": [1.0, 1.6],
            "ideal_speedup": [1.0, 2.0],
        }
    ).to_csv(tmp_path / "thread_scaling.csv", index=False)
    pd.DataFrame(
        {
            "workload": ["matrix_multiply", "elementwise_add"],
            "arithmetic_intensity": [20.0, 0.08],
            "achieved_gflops": [100.0, 2.0],
            "bound": ["compute-bound", "memory-bound"],
        }
    ).to_csv(tmp_path / "roofline.csv", index=False)
    pd.DataFrame(
        {
            "runtime": ["pytorch", "onnxruntime"],
            "latency_ms": [1.0, 0.8],
        }
    ).to_csv(tmp_path / "runtime_samples.csv", index=False)

    paths = generate_plots(tmp_path)

    assert len(paths) == 5
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
