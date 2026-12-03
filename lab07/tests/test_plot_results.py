from pathlib import Path

import pandas as pd

from lab07.src.plot_results import generate_plots


def test_generate_plots_writes_all_graded_figures(tmp_path: Path) -> None:
    pd.DataFrame([{"test_accuracy": 0.9}]).to_csv(
        tmp_path / "baseline.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "strategy": strategy,
                "observed_sparsity": sparsity,
                "test_accuracy": accuracy,
            }
            for strategy in ("global", "layerwise")
            for sparsity, accuracy in ((0.0, 0.9), (0.5, 0.89))
        ]
    ).to_csv(tmp_path / "unstructured_pruning.csv", index=False)
    pd.DataFrame(
        [
            {
                "filter_removal": 0.5,
                "test_accuracy": 0.89,
                "channels": "16x32x64",
            }
        ]
    ).to_csv(tmp_path / "structured_pruning.csv", index=False)
    pd.DataFrame(
        [
            {
                "training": training,
                "test_accuracy": accuracy,
                "dense_bytes": 1000,
                "latency_ms": latency,
            }
            for training, accuracy, latency in (
                ("plain", 0.88, 0.2),
                ("distilled", 0.89, 0.2),
            )
        ]
    ).to_csv(tmp_path / "distillation.csv", index=False)

    outputs = generate_plots(tmp_path)

    assert len(outputs) == 3
    assert all(path.is_file() and path.stat().st_size > 0 for path in outputs)
