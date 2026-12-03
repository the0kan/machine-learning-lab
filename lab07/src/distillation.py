"""Knowledge-distillation loss and student training."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader

from lab07.src.training import EpochRecord, FitResult, evaluate


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
    alpha: float,
) -> torch.Tensor:
    """Compute the manual's CE plus KL(student || teacher) objective."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    cross_entropy = F.cross_entropy(student_logits, labels)
    student_log = F.log_softmax(student_logits / temperature, dim=1)
    student_probability = student_log.exp()
    teacher_log = F.log_softmax(teacher_logits / temperature, dim=1)
    divergence = (student_probability * (student_log - teacher_log)).sum(dim=1).mean()
    return alpha * cross_entropy + (1.0 - alpha) * (temperature**2) * divergence


def fit_distilled(
    student: nn.Module,
    teacher: nn.Module,
    *,
    train_loader: DataLoader[Any],
    validation_loader: DataLoader[Any],
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    temperature: float,
    alpha: float,
    device: torch.device,
    checkpoint_path: Path,
) -> FitResult:
    """Train a student from frozen teacher logits and save the best state."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    student.to(device)
    teacher.to(device)
    teacher.eval()
    optimizer = Adam(
        student.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    history: list[EpochRecord] = []
    best_accuracy = float("-inf")
    best_epoch = 0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        started = perf_counter()
        student.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        for features, labels in train_loader:
            features = cast(torch.Tensor, features).to(device)
            labels = cast(torch.Tensor, labels).to(device)
            optimizer.zero_grad(set_to_none=True)
            student_logits = student(features)
            with torch.inference_mode():
                teacher_logits = teacher(features)
            loss = distillation_loss(
                student_logits,
                teacher_logits,
                labels,
                temperature=temperature,
                alpha=alpha,
            )
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            samples = int(labels.size(0))
            total_loss += float(loss.item()) * samples
            total_correct += int((student_logits.argmax(dim=1) == labels).sum().item())
            total_samples += samples
        if total_samples == 0:
            raise ValueError("training loader must contain at least one sample")

        validation = evaluate(student, validation_loader, criterion, device)
        record = EpochRecord(
            epoch=epoch,
            train_loss=total_loss / total_samples,
            train_accuracy=total_correct / total_samples,
            validation_loss=validation.loss,
            validation_accuracy=validation.accuracy,
            seconds=perf_counter() - started,
        )
        history.append(record)
        if validation.accuracy > best_accuracy:
            best_accuracy = validation.accuracy
            best_epoch = epoch
            torch.save(
                {
                    "model_state": student.state_dict(),
                    "epoch": epoch,
                    "validation_accuracy": best_accuracy,
                    "history": [asdict(item) for item in history],
                    "temperature": temperature,
                    "alpha": alpha,
                },
                checkpoint_path,
            )

    return FitResult(
        history=tuple(history),
        best_epoch=best_epoch,
        best_validation_accuracy=best_accuracy,
        checkpoint_path=checkpoint_path,
    )
