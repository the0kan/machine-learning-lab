"""Generate every graded Lab 9 benchmark plot."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd  # type: ignore[import-untyped]


def _save(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def generate_plots(results_dir: Path) -> tuple[Path, ...]:
    """Render latency, scaling, roofline, and runtime comparison evidence."""
    results_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    latency = pd.read_csv(results_dir / "latency_samples.csv")
    plt.figure(figsize=(7, 4.5))
    plt.hist(latency["latency_ms"], bins=min(20, len(latency)), edgecolor="black")
    plt.xlabel("Single-sample latency (ms)")
    plt.ylabel("Frequency")
    plt.title("Warm Single-sample Latency Distribution")
    path = results_dir / "latency_histogram.png"
    _save(path)
    outputs.append(path)

    batches = pd.read_csv(results_dir / "batch_throughput.csv")
    plt.figure(figsize=(7, 4.5))
    plt.plot(batches["batch_size"], batches["throughput_items_per_second"], marker="o")
    plt.xscale("log", base=2)
    plt.xlabel("Batch size")
    plt.ylabel("Throughput (items/s)")
    plt.title("Throughput Scaling by Batch Size")
    plt.grid(alpha=0.3)
    path = results_dir / "batch_throughput.png"
    _save(path)
    outputs.append(path)

    threads = pd.read_csv(results_dir / "thread_scaling.csv")
    plt.figure(figsize=(7, 4.5))
    plt.plot(
        threads["threads"], threads["observed_speedup"], marker="o", label="Observed"
    )
    plt.plot(
        threads["threads"],
        threads["ideal_speedup"],
        linestyle="--",
        label="Ideal linear",
    )
    plt.xlabel("CPU threads")
    plt.ylabel("Speedup relative to one thread")
    plt.title("CPU Thread Scaling")
    plt.grid(alpha=0.3)
    plt.legend()
    path = results_dir / "thread_speedup.png"
    _save(path)
    outputs.append(path)

    roofline = pd.read_csv(results_dir / "roofline.csv")
    plt.figure(figsize=(7, 4.5))
    for workload, group in roofline.groupby("workload"):
        plt.scatter(
            group["arithmetic_intensity"], group["achieved_gflops"], label=workload
        )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Arithmetic intensity (FLOP/byte)")
    plt.ylabel("Achieved performance (GFLOP/s)")
    plt.title("Measured Roofline Workloads")
    plt.grid(alpha=0.3, which="both")
    plt.legend()
    path = results_dir / "roofline.png"
    _save(path)
    outputs.append(path)

    runtimes = pd.read_csv(results_dir / "runtime_samples.csv")
    groups = [
        runtimes.loc[runtimes["runtime"] == runtime, "latency_ms"]
        for runtime in ("pytorch", "onnxruntime")
    ]
    plt.figure(figsize=(7, 4.5))
    plt.boxplot(groups, tick_labels=["PyTorch", "ONNX Runtime"])
    plt.ylabel("Single-sample latency (ms)")
    plt.title("Runtime Latency Variation")
    plt.grid(alpha=0.3, axis="y")
    path = results_dir / "runtime_comparison.png"
    _save(path)
    outputs.append(path)

    return tuple(outputs)
