"""Run a teacher-to-compact-student distillation ablation on fold one."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader

from project.src.config import load_config
from project.src.data import audit_subset, load_subset_records
from project.src.models import CompactSoundCNN, parameter_count
from project.src.run_cnn import balanced_sampler, load_or_create_features
from project.src.training import (
    CachedSpectrogramDataset,
    evaluate,
    fit,
    seed_everything,
)


def _load_standard_fold_score(path: Path, fold: int) -> float:
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["validation_fold"]) == fold:
                return float(row["macro_f1"])
    raise ValueError(f"missing fold {fold} in {path}")


def run() -> dict[str, float | int | bool]:
    config = load_config()
    seed_everything(config.seed + 700)
    records = load_subset_records(config.paths.metadata_csv, config.classes)
    audit_subset(records, config.classes)
    features = load_or_create_features(records, config)
    targets = np.asarray([record.target for record in records], dtype=np.int64)
    folds = np.asarray([record.fold for record in records], dtype=np.int64)
    validation_fold = 1
    train_mask = folds != validation_fold
    validation_mask = folds == validation_fold

    training_dataset = CachedSpectrogramDataset(
        features[train_mask], targets[train_mask], training=True, seed=config.seed + 701
    )
    validation_dataset = CachedSpectrogramDataset(
        features[validation_mask],
        targets[validation_mask],
        training=False,
        seed=config.seed,
    )
    training_loader = DataLoader(
        training_dataset,
        batch_size=config.training.batch_size,
        sampler=balanced_sampler(targets[train_mask], config.seed + 702),
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=0,
    )
    classes = len(config.classes)
    teacher = CompactSoundCNN(
        channels=(32, 64, 128),
        hidden_features=128,
        dropout=0.25,
        classes=classes,
    )
    teacher_result = fit(
        teacher,
        training_loader,
        validation_loader,
        epochs=config.training.epochs,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        patience=config.training.early_stopping_patience,
        checkpoint_path=config.paths.artifacts_dir / "distillation_teacher_fold_1.pt",
        device=torch.device("cpu"),
        classes=classes,
    )
    teacher.eval()

    student = CompactSoundCNN(
        channels=config.model.channels,
        hidden_features=config.model.hidden_features,
        dropout=config.model.dropout,
        classes=classes,
    )
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.training.epochs
    )
    hard_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
    temperature = 3.0
    alpha = 0.65
    best_score = -1.0
    best_epoch = 0
    stale_epochs = 0
    checkpoint = config.paths.artifacts_dir / "distilled_student_fold_1.pt"
    for epoch in range(1, config.training.epochs + 1):
        student.train()
        for batch_features, labels in training_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.inference_mode():
                teacher_logits = teacher(batch_features)
            student_logits = student(batch_features)
            supervised = hard_loss(student_logits, labels)
            distillation = functional.kl_div(
                functional.log_softmax(student_logits / temperature, dim=1),
                functional.softmax(teacher_logits / temperature, dim=1),
                reduction="batchmean",
            ) * (temperature**2)
            loss = alpha * supervised + (1.0 - alpha) * distillation
            loss.backward()
            optimizer.step()
        scheduler.step()
        _, _, macro_f1, _, _ = evaluate(
            student,
            validation_loader,
            hard_loss,
            torch.device("cpu"),
            classes,
        )
        if macro_f1 > best_score + 1e-4:
            best_score = macro_f1
            best_epoch = epoch
            stale_epochs = 0
            torch.save(student.state_dict(), checkpoint)
        else:
            stale_epochs += 1
        if stale_epochs >= config.training.early_stopping_patience:
            break

    student.load_state_dict(
        cast(
            dict[str, torch.Tensor],
            torch.load(checkpoint, map_location="cpu", weights_only=True),
        )
    )
    standard_score = _load_standard_fold_score(
        config.paths.results_dir / "cnn_folds.csv", validation_fold
    )
    summary: dict[str, float | int | bool] = {
        "validation_fold": validation_fold,
        "standard_student_macro_f1": standard_score,
        "teacher_macro_f1": teacher_result.best_macro_f1,
        "distilled_student_macro_f1": best_score,
        "distilled_student_best_epoch": best_epoch,
        "teacher_parameters": parameter_count(teacher),
        "student_parameters": parameter_count(student),
        "distillation_improved_fold": best_score > standard_score,
        "temperature": temperature,
        "supervised_loss_weight": alpha,
    }
    (config.paths.results_dir / "distillation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[distillation] standard={standard_score:.4f}, "
        f"teacher={teacher_result.best_macro_f1:.4f}, student={best_score:.4f}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run()
