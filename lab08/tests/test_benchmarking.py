from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from lab07.src.models import StudentCNN
from lab08.src.benchmarking import benchmark_variants
from lab08.src.quantized_models import dynamic_quantize


def test_benchmark_variants_records_accuracy_latency_and_size(tmp_path: Path) -> None:
    images = torch.randn(6, 1, 28, 28)
    labels = torch.arange(6) % 10
    loader = DataLoader(TensorDataset(images, labels), batch_size=3)
    models = {
        "baseline": StudentCNN().eval(),
        "dynamic_quant": dynamic_quantize(StudentCNN(), backend="qnnpack"),
    }

    rows = benchmark_variants(
        models,
        loader,
        artifact_dir=tmp_path,
        backend="qnnpack",
        warmup_runs=0,
        timed_runs=1,
    )

    assert [row["variant"] for row in rows] == ["baseline", "dynamic_quant"]
    assert all(0.0 <= float(row["test_accuracy"]) <= 1.0 for row in rows)
    assert all(float(row["latency_ms"]) > 0.0 for row in rows)
    assert all(int(row["model_size_bytes"]) > 0 for row in rows)
    assert rows[0]["precision"] == "FP32"
    assert rows[1]["precision"] == "INT8 dynamic"
    assert rows[1]["backend"] == "qnnpack"
    assert (tmp_path / "baseline.pt").is_file()
    assert (tmp_path / "dynamic_quant.pt").is_file()
