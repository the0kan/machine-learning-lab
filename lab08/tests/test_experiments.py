from pathlib import Path

import torch

from lab07.src.models import StudentCNN, TeacherCNN
from lab07.src.structured import structured_prune_filters
from lab08.src.experiments import (
    analyze_weight_tensor,
    build_variants,
    load_float_variants,
)


def _write_lab7_checkpoints(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    teacher = TeacherCNN()
    pruned = structured_prune_filters(teacher, 0.5)
    student = StudentCNN()
    torch.save({"model_state": teacher.state_dict()}, directory / "teacher_baseline.pt")
    torch.save({"model_state": pruned.state_dict()}, directory / "structured_0.50.pt")
    torch.save(
        {"model_state": student.state_dict()}, directory / "student_distilled.pt"
    )


def test_load_float_variants_restores_required_lab7_models(tmp_path: Path) -> None:
    _write_lab7_checkpoints(tmp_path)

    variants = load_float_variants(tmp_path)

    assert set(variants) == {"baseline", "pruned", "distilled"}
    assert variants["baseline"].channels == (32, 64, 128)
    assert variants["pruned"].channels == (16, 32, 64)
    assert variants["distilled"].channels == (16, 32, 48)


def test_build_variants_creates_all_manual_comparisons(tmp_path: Path) -> None:
    _write_lab7_checkpoints(tmp_path)
    floats = load_float_variants(tmp_path)
    calibration_batches = (
        (torch.randn(8, 1, 28, 28), torch.zeros(8, dtype=torch.long)),
    )

    variants = build_variants(
        floats,
        calibration_batches,
        backend="qnnpack",
        calibration_images=8,
    )

    assert set(variants) == {
        "baseline",
        "pruned",
        "distilled",
        "dynamic_quant",
        "static_quant",
        "pruned_quant",
        "distilled_quant",
    }
    assert "DynamicQuantizedLinear" in repr(variants["dynamic_quant"])
    assert "QuantizedConvReLU2d" in repr(variants["static_quant"])


def test_weight_analysis_contains_both_scaling_modes_and_three_bit_widths() -> None:
    weights = torch.tensor([[-1.0, -0.5, 0.0], [-0.1, 0.0, 0.1]])

    rows = analyze_weight_tensor(weights, bits=(8, 4, 2))

    assert len(rows) == 6
    assert {(row["bits"], row["scaling"]) for row in rows} == {
        (bits, scaling)
        for bits in (8, 4, 2)
        for scaling in ("per_tensor", "per_channel")
    }
    assert all(float(row["mse"]) >= 0.0 for row in rows)
