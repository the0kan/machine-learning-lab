from pathlib import Path

import torch

from lab07.src.models import StudentCNN
from lab08.src.onnx_export import export_and_validate


def test_onnx_export_matches_pytorch_within_manual_tolerance(tmp_path: Path) -> None:
    model = StudentCNN().eval()
    sample = torch.randn(4, 1, 28, 28)
    output_path = tmp_path / "student.onnx"

    result = export_and_validate(
        model,
        output_path,
        sample,
        warmup_runs=1,
        timed_runs=3,
    )

    assert output_path.is_file()
    assert result.maximum_absolute_error < 1e-4
    assert result.output_shape == (4, 10)
    assert result.latency_ms > 0.0
    assert result.size_bytes == output_path.stat().st_size
