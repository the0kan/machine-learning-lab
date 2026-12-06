from pathlib import Path

import pandas as pd

from lab08.src.plot_results import generate_tradeoff_plots


def test_tradeoff_plots_include_all_seven_variants(tmp_path: Path) -> None:
    variants = [
        "baseline",
        "pruned",
        "distilled",
        "dynamic_quant",
        "static_quant",
        "pruned_quant",
        "distilled_quant",
    ]
    pd.DataFrame(
        [
            {
                "variant": variant,
                "test_accuracy": 0.9 - index * 0.001,
                "latency_ms": 1.0 + index,
                "model_size_bytes": 1_000_000 - index * 100_000,
            }
            for index, variant in enumerate(variants)
        ]
    ).to_csv(tmp_path / "variant_comparison.csv", index=False)

    latency_plot, size_plot = generate_tradeoff_plots(tmp_path)

    assert latency_plot.is_file() and latency_plot.stat().st_size > 0
    assert size_plot.is_file() and size_plot.stat().st_size > 0
