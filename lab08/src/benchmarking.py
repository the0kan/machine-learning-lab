"""Accuracy, storage, and CPU-latency measurement for Lab 8 variants."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from lab07.src.benchmark import benchmark_latency_ms
from lab07.src.training import evaluate
from lab08.src.experiments import ResultRow


def _precision(variant: str) -> str:
    if variant == "dynamic_quant":
        return "INT8 dynamic"
    if variant.endswith("_quant"):
        return "INT8 static"
    return "FP32"


def benchmark_variants(
    models: dict[str, nn.Module],
    test_loader: DataLoader[Any],
    *,
    artifact_dir: Path,
    backend: str,
    warmup_runs: int,
    timed_runs: int,
) -> list[ResultRow]:
    """Measure all deployment metrics required by the comparison table."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros(1, 1, 28, 28)
    criterion = nn.CrossEntropyLoss()
    rows: list[ResultRow] = []
    for variant, model in models.items():
        model.eval()
        metrics = evaluate(model, test_loader, criterion, torch.device("cpu"))
        artifact_path = artifact_dir / f"{variant}.pt"
        torch.save(model.state_dict(), artifact_path)
        precision = _precision(variant)
        rows.append(
            {
                "variant": variant,
                "precision": precision,
                "backend": backend if precision.startswith("INT8") else "FP32 CPU",
                "test_accuracy": metrics.accuracy,
                "test_loss": metrics.loss,
                "latency_ms": benchmark_latency_ms(
                    model,
                    sample,
                    warmup_runs=warmup_runs,
                    timed_runs=timed_runs,
                ),
                "model_size_bytes": artifact_path.stat().st_size,
            }
        )
    return rows
