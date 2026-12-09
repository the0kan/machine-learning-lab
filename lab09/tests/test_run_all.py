from pathlib import Path

from lab09.src.run_all import run_all


def test_quick_workflow_writes_all_non_energy_evidence(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    artifacts_dir = tmp_path / "artifacts"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
seed: 42
warmup_runs: 0
timed_runs: 2
batch_sizes: [1, 2]
thread_counts: [1]
matrix_sizes: [16]
thread_batch_size: 2
published_memory_bandwidth_gbps: 273.0
roofline_warmup_runs: 0
roofline_timed_runs: 1
energy_training_epochs: 1
energy_inference_passes: 1
codecarbon_country_iso_code: POL
paths:
  results_dir: {results_dir}
  artifacts_dir: {artifacts_dir}
  baseline_state: lab08/artifacts/baseline.pt
  onnx_model: lab08/artifacts/baseline.onnx
""".strip() + "\n",
        encoding="utf-8",
    )

    run_all(config_path, include_energy=False)

    expected = {
        "latency_samples.csv",
        "latency_summary.json",
        "batch_throughput.csv",
        "thread_scaling.csv",
        "roofline.csv",
        "runtime_samples.csv",
        "runtime_comparison.json",
        "run_metadata.json",
        "latency_histogram.png",
        "batch_throughput.png",
        "thread_speedup.png",
        "roofline.png",
        "runtime_comparison.png",
    }
    assert expected <= {path.name for path in results_dir.iterdir()}
    assert all(b"\r\n" not in path.read_bytes() for path in results_dir.glob("*.csv"))
