"""Run the complete, resumable Lab 7 workflow from the repository root."""

from __future__ import annotations

import csv
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from lab07.src.benchmark import (
    benchmark_latency_ms,
    estimate_energy_kwh,
    profile_macs,
    save_dense_state,
)
from lab07.src.config import LabConfig, load_config
from lab07.src.data import LoaderBundle, create_dataloaders, seed_everything
from lab07.src.models import StudentCNN, TeacherCNN, parameter_count
from lab07.src.plot_results import generate_plots
from lab07.src.pruning import model_sparsity
from lab07.src.structured import structured_prune_filters
from lab07.src.studies import (
    run_distillation_study,
    run_structured_study,
    run_unstructured_study,
)
from lab07.src.training import evaluate, fit


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _load_state(model: nn.Module, path: Path, device: torch.device) -> nn.Module:
    payload = torch.load(path, map_location=device, weights_only=False)
    state = {
        name: value
        for name, value in payload["model_state"].items()
        if name.split(".")[-1] not in {"total_ops", "total_params"}
    }
    model.load_state_dict(state)
    return model.to(device)


def _train_or_load_teacher(config: LabConfig, loaders: LoaderBundle) -> TeacherCNN:
    checkpoint = config.paths.checkpoint_dir / "teacher_baseline.pt"
    device = torch.device(config.device)
    seed_everything(config.seed)
    teacher = TeacherCNN()
    if checkpoint.exists():
        print("[baseline] using existing teacher checkpoint", flush=True)
        _load_state(teacher, checkpoint, device)
    else:
        print("[baseline] training oversized teacher", flush=True)
        result = fit(
            teacher,
            train_loader=loaders.train,
            validation_loader=loaders.validation,
            epochs=config.training.baseline_epochs,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            device=device,
            checkpoint_path=checkpoint,
        )
        _write_rows(
            config.paths.results_dir / "baseline_history.csv",
            [asdict(record) for record in result.history],
        )
        _load_state(teacher, checkpoint, device)

    test = evaluate(teacher, loaders.test, nn.CrossEntropyLoss(), device)
    sample = torch.zeros(1, 1, 28, 28, device=device)
    baseline_row: dict[str, Any] = {
        "model": "teacher_baseline",
        "test_accuracy": test.accuracy,
        "test_loss": test.loss,
        "parameters": parameter_count(teacher),
        "macs": profile_macs(teacher, sample),
        "dense_bytes": save_dense_state(
            teacher, config.paths.results_dir / "models" / "teacher_baseline.pt"
        ),
        "latency_ms": benchmark_latency_ms(
            teacher,
            sample,
            warmup_runs=config.benchmark.warmup_runs,
            timed_runs=config.benchmark.timed_runs,
        ),
    }
    _write_rows(config.paths.results_dir / "baseline.csv", [baseline_row])
    return teacher


def _study_complete(path: Path, expected_rows: int) -> bool:
    if not path.exists():
        return False
    with path.open(encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle)) == expected_rows


def _run_studies(config: LabConfig, loaders: LoaderBundle, teacher: TeacherCNN) -> None:
    unstructured_path = config.paths.results_dir / "unstructured_pruning.csv"
    if _study_complete(
        unstructured_path, 2 * len(config.pruning.unstructured_sparsities)
    ):
        print("[pruning] using complete unstructured results", flush=True)
    else:
        print("[pruning] running global and layer-wise magnitude pruning", flush=True)
        run_unstructured_study(teacher, loaders, config)

    structured_path = config.paths.results_dir / "structured_pruning.csv"
    if _study_complete(structured_path, len(config.pruning.structured_amounts)):
        print("[pruning] using complete structured results", flush=True)
    else:
        print("[pruning] running physical filter pruning", flush=True)
        run_structured_study(teacher, loaders, config)

    distillation_path = config.paths.results_dir / "distillation.csv"
    if _study_complete(distillation_path, 2):
        print("[distillation] using complete student results", flush=True)
    else:
        print("[distillation] training plain and distilled students", flush=True)
        run_distillation_study(teacher, loaders, config)


def _efficiency_models(
    config: LabConfig,
    teacher: TeacherCNN,
) -> list[tuple[str, nn.Module, str]]:
    device = torch.device(config.device)
    global_model = TeacherCNN()
    _load_state(
        global_model,
        config.paths.checkpoint_dir / "unstructured_global_0.75.pt",
        device,
    )
    structured_model = structured_prune_filters(deepcopy(teacher), 0.5)
    _load_state(
        structured_model,
        config.paths.checkpoint_dir / "structured_0.50.pt",
        device,
    )
    plain = StudentCNN()
    _load_state(plain, config.paths.checkpoint_dir / "student_plain.pt", device)
    distilled = StudentCNN()
    _load_state(distilled, config.paths.checkpoint_dir / "student_distilled.pt", device)
    return [
        ("teacher", teacher, "accuracy reference"),
        ("global_75", global_model, "unstructured weight compression"),
        ("structured_50", structured_model, "physical compute reduction"),
        ("student_plain", plain, "compact model"),
        ("student_distilled", distilled, "compact model plus teacher knowledge"),
    ]


def _run_efficiency_table(
    config: LabConfig,
    loaders: LoaderBundle,
    teacher: TeacherCNN,
) -> None:
    print("[efficiency] measuring model, compute, and estimated energy", flush=True)
    device = torch.device(config.device)
    sample = torch.zeros(1, 1, 28, 28, device=device)
    rows: list[dict[str, Any]] = []
    for name, model, data_pillar in _efficiency_models(config, teacher):
        model.to(device)
        test = evaluate(model, loaders.test, nn.CrossEntropyLoss(), device)
        iterations = config.benchmark.energy_iterations
        energy = estimate_energy_kwh(
            model,
            sample,
            iterations=iterations,
            assumed_power_watts=15.0,
        )
        rows.append(
            {
                "model": name,
                "data_pillar": data_pillar,
                "test_accuracy": test.accuracy,
                "parameters": parameter_count(model),
                "weight_sparsity": model_sparsity(model),
                "macs": profile_macs(model, sample),
                "latency_ms": benchmark_latency_ms(
                    model,
                    sample,
                    warmup_runs=config.benchmark.warmup_runs,
                    timed_runs=config.benchmark.timed_runs,
                ),
                "energy_iterations": iterations,
                "estimated_energy_kwh": energy,
                "energy_method": "elapsed time x assumed 15 W CPU power",
            }
        )
    _write_rows(config.paths.results_dir / "efficiency_pillars.csv", rows)


def run_all(config_path: Path = Path("lab07/config.yaml")) -> None:
    """Execute all required Lab 7 studies and evidence generation."""
    config = load_config(config_path)
    config.paths.results_dir.mkdir(parents=True, exist_ok=True)
    config.paths.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)
    print("[data] loading deterministic Fashion-MNIST split", flush=True)
    loaders = create_dataloaders(config)
    teacher = _train_or_load_teacher(config, loaders)
    _run_studies(config, loaders, teacher)
    _run_efficiency_table(config, loaders, teacher)
    generate_plots(config.paths.results_dir)
    print("[done] Lab 7 evidence generated", flush=True)


if __name__ == "__main__":
    run_all()
