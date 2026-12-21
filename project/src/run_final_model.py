"""Train and export the final all-data HearSafe deployment model."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from project.src.config import load_config
from project.src.data import audit_subset, load_subset_records
from project.src.deployment import build_model, static_int8_quantize
from project.src.run_cnn import balanced_sampler, load_or_create_features
from project.src.training import (
    CachedSpectrogramDataset,
    fit_fixed_epochs,
    seed_everything,
)


def _selected_epochs(results_dir: Path) -> tuple[int, list[int]]:
    path = results_dir / "cnn_folds.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        fold_epochs = [int(row["best_epoch"]) for row in csv.DictReader(handle)]
    if len(fold_epochs) != 5:
        raise ValueError("cnn_folds.csv must contain five fold results")
    return int(np.median(fold_epochs)), fold_epochs


def run(config_path: Path = Path("project/config.yaml")) -> dict[str, Any]:
    config = load_config(config_path)
    seed_everything(config.seed)
    records = load_subset_records(config.paths.metadata_csv, config.classes)
    audit_subset(records, config.classes)
    features = load_or_create_features(records, config)
    targets = np.asarray([record.target for record in records], dtype=np.int64)
    epochs, fold_epochs = _selected_epochs(config.paths.results_dir)

    dataset = CachedSpectrogramDataset(
        features, targets, training=True, seed=config.seed + 100
    )
    loader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        sampler=balanced_sampler(targets, config.seed + 100),
        num_workers=0,
    )
    model = build_model(config)
    checkpoint = config.paths.artifacts_dir / "hearsafe_final_fp32_state.pt"
    history = fit_fixed_epochs(
        model,
        loader,
        epochs=epochs,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        checkpoint_path=checkpoint,
        device=torch.device("cpu"),
    )
    model.eval()
    int8_model = static_int8_quantize(model, features)
    example = torch.from_numpy(features[:1]).float()
    fp32_artifact = config.paths.artifacts_dir / "hearsafe_final_fp32.ts"
    int8_artifact = config.paths.artifacts_dir / "hearsafe_final_int8.ts"
    torch.jit.save(torch.jit.trace(model, example), fp32_artifact)
    torch.jit.save(torch.jit.trace(int8_model, example), int8_artifact)

    deployment = json.loads(
        (config.paths.results_dir / "deployment_summary.json").read_text(
            encoding="utf-8"
        )
    )
    recommended = str(deployment["recommended_model"])
    artifact = int8_artifact if recommended == "int8" else fp32_artifact
    summary: dict[str, Any] = {
        "training_scope": f"all_{len(records)}_selected_clips",
        "evaluation_warning": (
            "This all-data artifact has no independent score. Report the existing "
            "five-fold cross-validation metrics for expected generalization."
        ),
        "epoch_selection": "median_best_epoch_from_five_fold_cv",
        "fold_best_epochs": fold_epochs,
        "selected_epochs": epochs,
        "final_training_metrics": asdict(history[-1]),
        "fp32_artifact": str(fp32_artifact),
        "fp32_torchscript_size_bytes": fp32_artifact.stat().st_size,
        "int8_artifact": str(int8_artifact),
        "int8_torchscript_size_bytes": int8_artifact.stat().st_size,
        "recommended_model": recommended,
        "recommended_artifact": str(artifact),
        "confidence_threshold": deployment["confidence_thresholds"][recommended][
            "threshold"
        ],
        "classes": list(config.classes),
    }
    (config.paths.results_dir / "final_model_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (config.paths.results_dir / "final_training_history.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(history[0])))
        writer.writeheader()
        writer.writerows(asdict(row) for row in history)
    print(
        f"[final] trained all {len(records)} clips for {epochs} epochs; "
        f"recommended={recommended}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run()
