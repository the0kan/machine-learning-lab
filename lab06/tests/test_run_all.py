from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from lab06.src.data import DatasetSources
from lab06.src.run_all import run_all


def _tiny_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        f"""
seed: 42
device: cpu
paths:
  data_dir: {tmp_path / 'data'}
  results_dir: {tmp_path / 'results'}
  checkpoint_dir: {tmp_path / 'checkpoints'}
  mlflow_dir: {tmp_path / 'mlruns'}
training:
  epochs: 1
  batch_size: 4
  num_workers: 0
  learning_rate: 0.001
  optimizer: adam
  momentum: 0.9
  scheduler: step
  accumulation_steps: 1
data:
  train_size: 8
  validation_size: 4
studies:
  worker_counts: [0]
  batch_sizes: [4]
  schedulers: [step]
  optimizers: [adam]
  batch_epochs: 1
  comparison_epochs: 1
  resume_epochs: 4
  interrupt_epoch: 3
  accumulation_batch_size: 2
  accumulation_steps: 2
  reference_batch_size: 4
profiler:
  wait_steps: 0
  warmup_steps: 1
  active_steps: 1
mlflow:
  experiment_name: lab06-workflow-test
""",
        encoding="utf-8",
    )
    return path


def _datasets() -> DatasetSources:
    generator = torch.Generator().manual_seed(21)
    images = torch.randn(12, 1, 28, 28, generator=generator)
    labels = torch.arange(12) % 10
    test_images = torch.randn(6, 1, 28, 28, generator=generator)
    test_labels = torch.arange(6) % 10
    return DatasetSources(
        full_train=TensorDataset(images, labels),
        test=TensorDataset(test_images, test_labels),
    )


def test_run_all_tiny_mode_generates_every_stage_and_plot(tmp_path: Path) -> None:
    summary = run_all(_tiny_config(tmp_path), datasets=_datasets())
    results = tmp_path / "results"

    assert summary["status"] == "complete"
    assert set(summary["stages"]) == {
        "baseline",
        "profiler",
        "worker_study",
        "batch_study",
        "optimizer_scheduler_study",
        "accumulation_study",
        "resume_study",
        "plots",
    }
    required_tables = {
        "profiler_breakdown.csv",
        "worker_study.csv",
        "batch_size_study.csv",
        "optimizer_scheduler_study.csv",
        "accumulation_summary.csv",
        "accumulation_history.csv",
        "resume_comparison.csv",
    }
    assert required_tables <= {path.name for path in results.glob("*.csv")}
    required_plots = {
        "profiler_breakdown.png",
        "worker_throughput.png",
        "batch_tradeoffs.png",
        "optimizer_scheduler.png",
        "accumulation_comparison.png",
        "resume_comparison.png",
    }
    assert required_plots <= {path.name for path in results.glob("*.png")}
    state = json.loads((results / "workflow_state.json").read_text())
    assert state["status"] == "complete"
    saved_summary = json.loads((results / "run_summary.json").read_text())
    assert saved_summary == summary
