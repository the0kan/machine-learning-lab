"""Orchestration for the three Lab 7 compression studies."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from lab07.src.benchmark import (
    benchmark_latency_ms,
    profile_macs,
    save_dense_state,
    save_sparse_state,
)
from lab07.src.config import LabConfig
from lab07.src.data import LoaderBundle, seed_everything
from lab07.src.distillation import fit_distilled
from lab07.src.models import StudentCNN, TeacherCNN, parameter_count
from lab07.src.pruning import (
    FixedMasker,
    global_magnitude_masks,
    layerwise_magnitude_masks,
    model_sparsity,
)
from lab07.src.structured import structured_prune_filters
from lab07.src.training import evaluate, fit

ResultRow = dict[str, str | int | float]


def _write_rows(path: Path, rows: list[ResultRow]) -> None:
    if not rows:
        raise ValueError("at least one result row is required")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _restore_best(model: nn.Module, checkpoint: Path, device: torch.device) -> None:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])


def _common_metrics(
    model: nn.Module,
    loaders: LoaderBundle,
    config: LabConfig,
    *,
    artifact_stem: str,
    sparse_copy: bool = False,
) -> ResultRow:
    device = torch.device(config.device)
    model.to(device)
    test = evaluate(model, loaders.test, nn.CrossEntropyLoss(), device)
    sample = torch.zeros(1, 1, 28, 28, device=device)
    dense_bytes = save_dense_state(
        model, config.paths.results_dir / "models" / f"{artifact_stem}_dense.pt"
    )
    sparse_bytes = (
        save_sparse_state(
            model,
            config.paths.results_dir / "models" / f"{artifact_stem}_sparse.pt",
        )
        if sparse_copy
        else dense_bytes
    )
    return {
        "test_accuracy": test.accuracy,
        "test_loss": test.loss,
        "parameters": parameter_count(model),
        "macs": profile_macs(model, sample),
        "dense_bytes": dense_bytes,
        "sparse_bytes": sparse_bytes,
        "latency_ms": benchmark_latency_ms(
            model,
            sample,
            warmup_runs=config.benchmark.warmup_runs,
            timed_runs=config.benchmark.timed_runs,
        ),
    }


def run_unstructured_study(
    baseline: TeacherCNN,
    loaders: LoaderBundle,
    config: LabConfig,
    *,
    sparsities: Iterable[float] | None = None,
) -> list[ResultRow]:
    """Fine-tune fixed global and per-layer magnitude masks."""
    targets = tuple(sparsities or config.pruning.unstructured_sparsities)
    strategies = {
        "global": global_magnitude_masks,
        "layerwise": layerwise_magnitude_masks,
    }
    rows: list[ResultRow] = []
    for strategy, mask_factory in strategies.items():
        for target in targets:
            model = deepcopy(baseline)
            masker = FixedMasker(mask_factory(model, target))
            masker.apply(model)
            checkpoint = (
                config.paths.checkpoint_dir / f"unstructured_{strategy}_{target:.2f}.pt"
            )
            fit_result = fit(
                model,
                train_loader=loaders.train,
                validation_loader=loaders.validation,
                epochs=config.training.finetune_epochs,
                learning_rate=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
                device=torch.device(config.device),
                checkpoint_path=checkpoint,
                masker=masker,
            )
            _restore_best(model, checkpoint, torch.device(config.device))
            masker.apply(model)
            metrics = _common_metrics(
                model,
                loaders,
                config,
                artifact_stem=f"unstructured_{strategy}_{target:.2f}",
                sparse_copy=True,
            )
            rows.append(
                {
                    "strategy": strategy,
                    "target_sparsity": target,
                    "observed_sparsity": model_sparsity(model),
                    "best_epoch": fit_result.best_epoch,
                    "best_validation_accuracy": fit_result.best_validation_accuracy,
                    **metrics,
                }
            )
    _write_rows(config.paths.results_dir / "unstructured_pruning.csv", rows)
    return rows


def run_structured_study(
    baseline: TeacherCNN,
    loaders: LoaderBundle,
    config: LabConfig,
    *,
    amounts: Iterable[float] | None = None,
) -> list[ResultRow]:
    """Physically remove low-L2 convolution filters and fine-tune."""
    targets = tuple(amounts or config.pruning.structured_amounts)
    rows: list[ResultRow] = []
    for amount in targets:
        model = structured_prune_filters(deepcopy(baseline), amount)
        checkpoint = config.paths.checkpoint_dir / f"structured_{amount:.2f}.pt"
        fit_result = fit(
            model,
            train_loader=loaders.train,
            validation_loader=loaders.validation,
            epochs=config.training.finetune_epochs,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            device=torch.device(config.device),
            checkpoint_path=checkpoint,
        )
        _restore_best(model, checkpoint, torch.device(config.device))
        metrics = _common_metrics(
            model,
            loaders,
            config,
            artifact_stem=f"structured_{amount:.2f}",
        )
        rows.append(
            {
                "filter_removal": amount,
                "channels": "x".join(str(item) for item in model.channels),
                "best_epoch": fit_result.best_epoch,
                "best_validation_accuracy": fit_result.best_validation_accuracy,
                **metrics,
            }
        )
    _write_rows(config.paths.results_dir / "structured_pruning.csv", rows)
    return rows


def run_distillation_study(
    teacher: TeacherCNN,
    loaders: LoaderBundle,
    config: LabConfig,
) -> list[ResultRow]:
    """Compare a plain compact student with a distilled student."""
    rows: list[ResultRow] = []
    device = torch.device(config.device)
    for training in ("plain", "distilled"):
        seed_everything(config.seed)
        student = StudentCNN()
        checkpoint = config.paths.checkpoint_dir / f"student_{training}.pt"
        if training == "plain":
            fit_result = fit(
                student,
                train_loader=loaders.train,
                validation_loader=loaders.validation,
                epochs=config.training.student_epochs,
                learning_rate=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
                device=device,
                checkpoint_path=checkpoint,
            )
        else:
            fit_result = fit_distilled(
                student,
                teacher,
                train_loader=loaders.train,
                validation_loader=loaders.validation,
                epochs=config.training.student_epochs,
                learning_rate=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
                temperature=config.distillation.temperature,
                alpha=config.distillation.alpha,
                device=device,
                checkpoint_path=checkpoint,
            )
        _restore_best(student, checkpoint, device)
        metrics = _common_metrics(
            student,
            loaders,
            config,
            artifact_stem=f"student_{training}",
        )
        rows.append(
            {
                "training": training,
                "temperature": (
                    config.distillation.temperature if training == "distilled" else 0.0
                ),
                "alpha": config.distillation.alpha if training == "distilled" else 1.0,
                "best_epoch": fit_result.best_epoch,
                "best_validation_accuracy": fit_result.best_validation_accuracy,
                **metrics,
            }
        )
    _write_rows(config.paths.results_dir / "distillation.csv", rows)
    return rows
