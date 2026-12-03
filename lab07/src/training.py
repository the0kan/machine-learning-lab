"""Training and evaluation primitives for Lab 7."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, cast

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class LoopMetrics:
    """Sample-weighted metrics from one loader pass."""

    loss: float
    accuracy: float
    samples: int
    seconds: float


@dataclass(frozen=True)
class EpochRecord:
    """Training and validation metrics for one epoch."""

    epoch: int
    train_loss: float
    train_accuracy: float
    validation_loss: float
    validation_accuracy: float
    seconds: float


@dataclass(frozen=True)
class FitResult:
    """Persisted result of a supervised training run."""

    history: tuple[EpochRecord, ...]
    best_epoch: int
    best_validation_accuracy: float
    checkpoint_path: Path


class ParameterMasker(Protocol):
    """Behavior required to keep pruned weights fixed at zero."""

    def apply(self, model: nn.Module) -> None:
        """Apply masks directly to model parameters."""

    def mask_gradients(self, model: nn.Module) -> None:
        """Zero gradients associated with masked parameters."""


def _loop(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    optimizer: Adam | None,
) -> LoopMetrics:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    started = perf_counter()

    context = (
        torch.enable_grad()  # type: ignore[no-untyped-call]
        if training
        else torch.inference_mode()
    )
    with context:
        for features, labels in loader:
            features = cast(torch.Tensor, features).to(device)
            labels = cast(torch.Tensor, labels).to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = cast(torch.Tensor, criterion(logits, labels))
            if optimizer is not None:
                loss.backward()  # type: ignore[no-untyped-call]
                optimizer.step()
            samples = int(labels.size(0))
            total_loss += float(loss.item()) * samples
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_samples += samples

    if total_samples == 0:
        raise ValueError("loader must contain at least one sample")
    return LoopMetrics(
        loss=total_loss / total_samples,
        accuracy=total_correct / total_samples,
        samples=total_samples,
        seconds=perf_counter() - started,
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> LoopMetrics:
    """Evaluate a model without constructing gradients."""
    return _loop(model, loader, criterion, device, None)


def fit(
    model: nn.Module,
    *,
    train_loader: DataLoader[Any],
    validation_loader: DataLoader[Any],
    epochs: int,
    learning_rate: float,
    device: torch.device,
    checkpoint_path: Path,
    weight_decay: float = 0.0,
    masker: ParameterMasker | None = None,
) -> FitResult:
    """Train with Adam and save the best validation checkpoint."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    history: list[EpochRecord] = []
    best_accuracy = float("-inf")
    best_epoch = 0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if masker is not None:
        masker.apply(model)

    for epoch in range(1, epochs + 1):
        started = perf_counter()
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        loop_started = perf_counter()
        for features, labels in train_loader:
            features = cast(torch.Tensor, features).to(device)
            labels = cast(torch.Tensor, labels).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = cast(torch.Tensor, criterion(logits, labels))
            loss.backward()  # type: ignore[no-untyped-call]
            if masker is not None:
                masker.mask_gradients(model)
            optimizer.step()
            if masker is not None:
                masker.apply(model)
            samples = int(labels.size(0))
            total_loss += float(loss.item()) * samples
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_samples += samples
        if total_samples == 0:
            raise ValueError("training loader must contain at least one sample")
        train_metrics = LoopMetrics(
            loss=total_loss / total_samples,
            accuracy=total_correct / total_samples,
            samples=total_samples,
            seconds=perf_counter() - loop_started,
        )
        validation_metrics = evaluate(model, validation_loader, criterion, device)
        record = EpochRecord(
            epoch=epoch,
            train_loss=train_metrics.loss,
            train_accuracy=train_metrics.accuracy,
            validation_loss=validation_metrics.loss,
            validation_accuracy=validation_metrics.accuracy,
            seconds=perf_counter() - started,
        )
        history.append(record)
        if validation_metrics.accuracy > best_accuracy:
            best_accuracy = validation_metrics.accuracy
            best_epoch = epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "validation_accuracy": best_accuracy,
                    "history": [asdict(item) for item in history],
                },
                checkpoint_path,
            )

    return FitResult(
        history=tuple(history),
        best_epoch=best_epoch,
        best_validation_accuracy=best_accuracy,
        checkpoint_path=checkpoint_path,
    )
