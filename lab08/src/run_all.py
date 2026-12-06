"""Run the complete Lab 8 quantization and ONNX workflow."""

from __future__ import annotations

import csv
import json
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch
from torch.utils.data import DataLoader

from lab07.src.config import load_config as load_lab7_config
from lab07.src.data import create_dataloaders, seed_everything
from lab08.src.benchmarking import benchmark_variants
from lab08.src.config import load_config
from lab08.src.experiments import (
    CalibrationBatch,
    ResultRow,
    analyze_weight_tensor,
    build_variants,
    load_float_variants,
)
from lab08.src.manual_quantization import symmetric_quantize
from lab08.src.onnx_export import export_and_validate
from lab08.src.plot_results import generate_tradeoff_plots


def _write_rows(path: Path, rows: list[ResultRow]) -> None:
    if not rows:
        raise ValueError("at least one row is required")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _select_calibration_batches(
    train_loader: DataLoader[Any],
    *,
    image_limit: int,
    seed: int,
) -> tuple[CalibrationBatch, ...]:
    """Select an exact, deterministic random subset from training data."""
    if image_limit <= 0:
        raise ValueError("image_limit must be positive")
    random_loader = DataLoader(
        train_loader.dataset,
        batch_size=min(128, image_limit),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    batches: list[CalibrationBatch] = []
    seen = 0
    for features, labels in random_loader:
        features = cast(torch.Tensor, features)
        labels = cast(torch.Tensor, labels)
        remaining = image_limit - seen
        if remaining <= 0:
            break
        selected_features = features[:remaining]
        selected_labels = labels[:remaining]
        batches.append((selected_features, selected_labels))
        seen += int(selected_features.shape[0])
    if seen != image_limit:
        raise ValueError(f"training data provided {seen} of {image_limit} images")
    return tuple(batches)


def _manual_examples(weights: torch.Tensor, bits: tuple[int, ...]) -> dict[str, Any]:
    sample = weights.detach().reshape(-1)[:8]
    examples: dict[str, Any] = {
        "tensor": "teacher.fc1.weight",
        "tensor_shape": list(weights.shape),
        "formula": "scale=max(abs(W))/qmax; zero_point=0",
        "original_sample": [float(value) for value in sample],
        "bit_widths": {},
    }
    bit_widths = cast(dict[str, Any], examples["bit_widths"])
    for bit_width in bits:
        result = symmetric_quantize(
            weights,
            bits=bit_width,
            per_channel=False,
        )
        flat_quantized = result.quantized.reshape(-1)[:8]
        flat_reconstructed = result.reconstructed.reshape(-1)[:8]
        bit_widths[str(bit_width)] = {
            "qmin": result.qmin,
            "qmax": result.qmax,
            "zero_point": result.zero_point,
            "scale": float(result.scale.item()),
            "quantized_sample": [int(value) for value in flat_quantized],
            "reconstructed_sample": [float(value) for value in flat_reconstructed],
            "mse": result.mse,
        }
    return examples


def run_all(config_path: Path = Path("lab08/config.yaml")) -> None:
    """Generate every Lab 8 quantization, export, and comparison artifact."""
    config = load_config(config_path)
    config.results_dir.mkdir(parents=True, exist_ok=True)
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)

    print("[data] loading the deterministic Fashion-MNIST split", flush=True)
    loaders = create_dataloaders(load_lab7_config(Path("lab07/config.yaml")))
    calibration_batches = _select_calibration_batches(
        loaders.train,
        image_limit=config.calibration_images,
        seed=config.seed,
    )

    print("[models] restoring Lab 7 checkpoints", flush=True)
    float_variants = load_float_variants(config.lab7_checkpoint_dir)
    teacher_weights = float_variants["baseline"].fc1.weight.detach()
    manual_rows = analyze_weight_tensor(
        teacher_weights,
        bits=config.manual_bits,
    )
    _write_rows(config.results_dir / "manual_quantization.csv", manual_rows)
    _write_json(
        config.results_dir / "manual_quantization_examples.json",
        _manual_examples(teacher_weights, config.manual_bits),
    )

    print("[quantization] building seven deployment variants", flush=True)
    variants = build_variants(
        float_variants,
        calibration_batches,
        backend=config.backend,
        calibration_images=config.calibration_images,
    )
    comparison = benchmark_variants(
        variants,
        loaders.test,
        artifact_dir=config.artifacts_dir,
        backend=config.backend,
        warmup_runs=config.warmup_runs,
        timed_runs=config.timed_runs,
    )
    _write_rows(config.results_dir / "variant_comparison.csv", comparison)

    print("[onnx] exporting and validating the float baseline", flush=True)
    sample_features, _sample_labels = next(iter(loaders.test))
    onnx_result = export_and_validate(
        float_variants["baseline"],
        config.artifacts_dir / "baseline.onnx",
        cast(torch.Tensor, sample_features)[:8],
        warmup_runs=config.warmup_runs,
        timed_runs=config.timed_runs,
    )
    if onnx_result.maximum_absolute_error >= config.onnx_tolerance:
        raise RuntimeError(
            "ONNX output error exceeded tolerance: "
            f"{onnx_result.maximum_absolute_error} >= {config.onnx_tolerance}"
        )
    _write_json(
        config.results_dir / "onnx_validation.json",
        asdict(onnx_result),
    )

    generate_tradeoff_plots(config.results_dir)
    _write_json(
        config.results_dir / "run_metadata.json",
        {
            "seed": config.seed,
            "backend": config.backend,
            "calibration_images": config.calibration_images,
            "manual_bits": list(config.manual_bits),
            "onnx_tolerance": config.onnx_tolerance,
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
    )
    print("[done] Lab 8 evidence generated", flush=True)


if __name__ == "__main__":
    run_all()
