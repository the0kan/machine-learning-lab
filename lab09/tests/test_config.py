from pathlib import Path

import pytest

from lab09.src.config import load_config


def test_load_config_reads_controlled_protocol(tmp_path: Path) -> None:
    path = tmp_path / "lab09.yaml"
    path.write_text(
        """
seed: 42
warmup_runs: 10
timed_runs: 100
batch_sizes: [1, 2, 4, 8, 16, 32, 64, 128]
thread_counts: [1, 2, 4, 8, 14]
matrix_sizes: [128, 256, 512, 1024, 2048]
thread_batch_size: 128
published_memory_bandwidth_gbps: 273.0
paths:
  results_dir: lab09/results
  artifacts_dir: lab09/artifacts
  baseline_state: lab08/artifacts/baseline.pt
  onnx_model: lab08/artifacts/baseline.onnx
""".strip() + "\n",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.seed == 42
    assert config.batch_sizes == (1, 2, 4, 8, 16, 32, 64, 128)
    assert config.thread_counts[-1] == 14
    assert config.published_memory_bandwidth_gbps == pytest.approx(273.0)
    assert config.codecarbon_default_cpu_power_watts == 30
    assert config.results_dir == Path("lab09/results")


def test_load_config_rejects_missing_single_sample_batch(tmp_path: Path) -> None:
    path = tmp_path / "lab09.yaml"
    path.write_text(
        """
seed: 42
warmup_runs: 10
timed_runs: 100
batch_sizes: [2, 4]
thread_counts: [1]
matrix_sizes: [128]
thread_batch_size: 128
published_memory_bandwidth_gbps: 273.0
paths:
  results_dir: lab09/results
  artifacts_dir: lab09/artifacts
  baseline_state: lab08/artifacts/baseline.pt
  onnx_model: lab08/artifacts/baseline.onnx
""".strip() + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="batch size 1"):
        load_config(path)
