from pathlib import Path

import torch
from torch import nn

from lab07.src.benchmark import (
    benchmark_energy_kwh,
    benchmark_latency_ms,
    estimate_energy_kwh,
    profile_macs,
    save_dense_state,
    save_sparse_state,
)
from lab07.src.models import StudentCNN, TeacherCNN


def test_sparse_serialization_reduces_highly_sparse_model_size(tmp_path: Path) -> None:
    model = nn.Sequential(nn.Linear(100, 100, bias=False))
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].weight.flatten()[:500] = 1.0

    dense_size = save_dense_state(model, tmp_path / "dense.pt")
    sparse_size = save_sparse_state(model, tmp_path / "sparse.pt")

    assert dense_size == (tmp_path / "dense.pt").stat().st_size
    assert sparse_size == (tmp_path / "sparse.pt").stat().st_size
    assert sparse_size < dense_size


def test_latency_and_macs_reflect_physical_model() -> None:
    teacher = TeacherCNN()
    student = StudentCNN()
    sample = torch.zeros(1, 1, 28, 28)

    latency = benchmark_latency_ms(teacher, sample, warmup_runs=1, timed_runs=3)
    teacher_macs = profile_macs(teacher, sample)
    student_macs = profile_macs(student, sample)

    assert latency > 0.0
    assert teacher_macs > student_macs > 0
    assert "total_ops" not in teacher.state_dict()
    assert "total_params" not in teacher.state_dict()


def test_energy_benchmark_returns_tracker_measurement() -> None:
    class Measurement:
        energy_consumed = 0.000123

    class FakeTracker:
        final_emissions_data = Measurement()

        def start(self) -> None:
            return None

        def stop(self) -> float:
            return 0.0

    energy = benchmark_energy_kwh(
        StudentCNN(),
        torch.zeros(1, 1, 28, 28),
        iterations=2,
        tracker_factory=FakeTracker,
    )

    assert energy == 0.000123


def test_energy_estimate_uses_elapsed_time_and_assumed_power() -> None:
    times = iter((10.0, 12.0))

    energy = estimate_energy_kwh(
        StudentCNN(),
        torch.zeros(1, 1, 28, 28),
        iterations=2,
        assumed_power_watts=15.0,
        clock=lambda: next(times),
    )

    assert energy == 2.0 * 15.0 / 3_600_000.0
