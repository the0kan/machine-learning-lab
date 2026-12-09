"""Run the complete Lab 9 benchmarking and acceleration workflow."""

from __future__ import annotations

import csv
import json
import platform
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil  # type: ignore[import-untyped]
import torch
from torch import nn

from lab07.src.config import load_config as load_lab7_config
from lab07.src.data import create_dataloaders, seed_everything
from lab07.src.models import TeacherCNN
from lab07.src.training import evaluate, fit
from lab09.src.benchmarks import (
    benchmark_batch_sizes,
    benchmark_pytorch_onnx,
    benchmark_single_sample,
    benchmark_thread_counts,
    load_baseline_model,
)
from lab09.src.config import Lab9Config, load_config
from lab09.src.energy import EnergyResult, track_energy
from lab09.src.plotting import generate_plots
from lab09.src.roofline import benchmark_roofline


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("at least one row is required")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _run_energy_measurements(
    config: Lab9Config,
    baseline: nn.Module,
) -> tuple[EnergyResult, EnergyResult]:
    """Estimate one full training run and one full-test inference run."""
    lab7_config = load_lab7_config(Path("lab07/config.yaml"))
    loaders = create_dataloaders(lab7_config)
    training_model = TeacherCNN()

    def training_workload() -> None:
        fit(
            training_model,
            train_loader=loaders.train,
            validation_loader=loaders.validation,
            epochs=config.energy_training_epochs,
            learning_rate=lab7_config.training.learning_rate,
            weight_decay=lab7_config.training.weight_decay,
            device=torch.device("cpu"),
            checkpoint_path=config.artifacts_dir / "energy_training_checkpoint.pt",
        )

    training = track_energy(
        training_workload,
        project_name="lab09-training",
        experiment_id="training",
        output_dir=config.results_dir,
        country_iso_code=config.codecarbon_country_iso_code,
        default_cpu_power_watts=config.codecarbon_default_cpu_power_watts,
    )

    inference_model = deepcopy(baseline).eval()
    criterion = nn.CrossEntropyLoss()

    def inference_workload() -> None:
        for _ in range(config.energy_inference_passes):
            evaluate(inference_model, loaders.test, criterion, torch.device("cpu"))

    inference = track_energy(
        inference_workload,
        project_name="lab09-inference",
        experiment_id="inference",
        output_dir=config.results_dir,
        country_iso_code=config.codecarbon_country_iso_code,
        default_cpu_power_watts=config.codecarbon_default_cpu_power_watts,
    )
    return training, inference


def run_all(
    config_path: Path = Path("lab09/config.yaml"),
    *,
    include_energy: bool = True,
) -> None:
    """Generate every required Lab 9 measurement, table, and plot."""
    config = load_config(config_path)
    config.results_dir.mkdir(parents=True, exist_ok=True)
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)
    baseline: nn.Module = load_baseline_model(config.baseline_state)

    print("[latency] single-sample percentiles and cold start", flush=True)
    latency = benchmark_single_sample(
        baseline,
        warmup_runs=config.warmup_runs,
        timed_runs=config.timed_runs,
    )
    _write_rows(
        config.results_dir / "latency_samples.csv",
        [
            {"run": index, "latency_ms": value}
            for index, value in enumerate(latency.samples_ms, 1)
        ],
    )
    _write_json(
        config.results_dir / "latency_summary.json",
        {
            **asdict(latency.summary),
            "cold_start_ms": latency.cold_start_ms,
            "cold_start_ratio": latency.cold_start_ratio,
        },
    )

    print("[scaling] batch throughput and CPU threads", flush=True)
    batch_rows = benchmark_batch_sizes(
        baseline,
        batch_sizes=config.batch_sizes,
        warmup_runs=config.warmup_runs,
        timed_runs=config.timed_runs,
    )
    _write_rows(
        config.results_dir / "batch_throughput.csv", [asdict(row) for row in batch_rows]
    )
    thread_rows = benchmark_thread_counts(
        baseline,
        thread_counts=config.thread_counts,
        batch_size=config.thread_batch_size,
        warmup_runs=config.warmup_runs,
        timed_runs=config.timed_runs,
    )
    _write_rows(
        config.results_dir / "thread_scaling.csv", [asdict(row) for row in thread_rows]
    )

    print("[roofline] matrix multiplication and element-wise addition", flush=True)
    roofline_rows = benchmark_roofline(
        matrix_sizes=config.matrix_sizes,
        warmup_runs=config.roofline_warmup_runs,
        timed_runs=config.roofline_timed_runs,
        published_memory_bandwidth_gbps=config.published_memory_bandwidth_gbps,
    )
    _write_rows(
        config.results_dir / "roofline.csv", [asdict(row) for row in roofline_rows]
    )

    print("[runtime] PyTorch versus ONNX Runtime", flush=True)
    runtimes = benchmark_pytorch_onnx(
        baseline,
        config.onnx_model,
        warmup_runs=config.warmup_runs,
        timed_runs=config.timed_runs,
    )
    runtime_samples = [
        {"runtime": "pytorch", "run": index, "latency_ms": value}
        for index, value in enumerate(runtimes.pytorch_samples_ms, 1)
    ] + [
        {"runtime": "onnxruntime", "run": index, "latency_ms": value}
        for index, value in enumerate(runtimes.onnx_samples_ms, 1)
    ]
    _write_rows(config.results_dir / "runtime_samples.csv", runtime_samples)
    _write_json(
        config.results_dir / "runtime_comparison.json",
        {**asdict(runtimes.comparison), "provider": runtimes.provider},
    )

    if include_energy:
        print("[energy] CodeCarbon training and inference estimates", flush=True)
        energy_rows = _run_energy_measurements(config, baseline)
        _write_rows(
            config.results_dir / "energy_summary.csv",
            [asdict(row) for row in energy_rows],
        )

    generate_plots(config.results_dir)
    _write_json(
        config.results_dir / "run_metadata.json",
        {
            "seed": config.seed,
            "warmup_runs": config.warmup_runs,
            "timed_runs": config.timed_runs,
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "logical_cpu_count": psutil.cpu_count(logical=True),
            "physical_cpu_count": psutil.cpu_count(logical=False),
            "published_memory_bandwidth_gbps": config.published_memory_bandwidth_gbps,
            "codecarbon_default_cpu_power_watts": config.codecarbon_default_cpu_power_watts,
            "published_bandwidth_source": "https://support.apple.com/en-il/121553",
            "cpu_fp32_peak_note": "Apple does not publish an official CPU FP32 FLOP peak for M4 Pro; the roofline uses the maximum measured matmul throughput as an empirical compute ceiling.",
        },
    )
    print("[done] Lab 9 evidence generated", flush=True)


if __name__ == "__main__":
    run_all()
