"""Training utilities for the compact HearSafe CNN."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score  # type: ignore[import-untyped]
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    train_loss: float
    train_accuracy: float
    validation_loss: float
    validation_accuracy: float
    validation_macro_f1: float


@dataclass(frozen=True)
class FitResult:
    history: list[EpochMetrics]
    best_epoch: int
    best_macro_f1: float


@dataclass(frozen=True)
class FinalEpochMetrics:
    epoch: int
    train_loss: float
    train_accuracy: float


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def spec_augment(feature: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Apply time shift, masking, and randomized background-like feature noise."""
    augmented = feature.clone()
    mel_bins, frames = augmented.shape[-2:]
    shift = int(torch.randint(-12, 13, (1,), generator=generator))
    augmented = torch.roll(augmented, shifts=shift, dims=-1)
    frequency_width = int(
        torch.randint(0, min(9, mel_bins + 1), (1,), generator=generator)
    )
    time_width = int(torch.randint(0, min(17, frames + 1), (1,), generator=generator))
    if frequency_width:
        start = int(
            torch.randint(0, mel_bins - frequency_width + 1, (1,), generator=generator)
        )
        augmented[..., start : start + frequency_width, :] = 0.0
    if time_width:
        start = int(
            torch.randint(0, frames - time_width + 1, (1,), generator=generator)
        )
        augmented[..., :, start : start + time_width] = 0.0
    noise = torch.randn(augmented.shape, generator=generator, dtype=augmented.dtype)
    noise_scale = float(torch.empty(1).uniform_(0.0, 0.04, generator=generator))
    return augmented + noise * noise_scale


class CachedSpectrogramDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset backed by precomputed non-augmented log-Mel arrays."""

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        *,
        training: bool,
        seed: int,
    ) -> None:
        if len(features) != len(targets):
            raise ValueError("features and targets must have equal length")
        self.features = torch.from_numpy(features).float()
        self.targets = torch.from_numpy(targets).long()
        self.training = training
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        feature = self.features[index]
        if self.training:
            feature = spec_augment(feature, self.generator)
        return feature, self.targets[index]


def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    classes: int,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    losses = 0.0
    targets: list[int] = []
    predictions: list[int] = []
    with torch.inference_mode():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            logits = model(features)
            losses += float(criterion(logits, labels)) * len(labels)
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    target_array = np.asarray(targets)
    prediction_array = np.asarray(predictions)
    return (
        losses / len(target_array),
        float(accuracy_score(target_array, prediction_array)),
        float(
            f1_score(
                target_array,
                prediction_array,
                labels=np.arange(classes),
                average="macro",
                zero_division=0,
            )
        ),
        target_array,
        prediction_array,
    )


def fit(
    model: nn.Module,
    training_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    validation_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    checkpoint_path: Path,
    device: torch.device,
    classes: int,
) -> FitResult:
    """Train with validation macro-F1 checkpointing and early stopping."""
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history: list[EpochMetrics] = []
    best_score = -1.0
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        train_targets: list[int] = []
        train_predictions: list[int] = []
        for features, labels in training_loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * len(labels)
            train_targets.extend(labels.cpu().tolist())
            train_predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
        scheduler.step()
        validation_loss, validation_accuracy, macro_f1, _, _ = evaluate(
            model, validation_loader, criterion, device, classes
        )
        history.append(
            EpochMetrics(
                epoch=epoch,
                train_loss=total_loss / len(train_targets),
                train_accuracy=float(accuracy_score(train_targets, train_predictions)),
                validation_loss=validation_loss,
                validation_accuracy=validation_accuracy,
                validation_macro_f1=macro_f1,
            )
        )
        if macro_f1 > best_score + 1e-4:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            best_score = macro_f1
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(cast(dict[str, torch.Tensor], state))
    return FitResult(history=history, best_epoch=best_epoch, best_macro_f1=best_score)


def fit_fixed_epochs(
    model: nn.Module,
    training_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    checkpoint_path: Path,
    device: torch.device,
) -> list[FinalEpochMetrics]:
    """Train a deployment model for a CV-selected fixed epoch budget."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history: list[FinalEpochMetrics] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        targets: list[int] = []
        predictions: list[int] = []
        for features, labels in training_loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * len(labels)
            targets.extend(labels.detach().cpu().tolist())
            predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
        scheduler.step()
        history.append(
            FinalEpochMetrics(
                epoch=epoch,
                train_loss=total_loss / len(targets),
                train_accuracy=float(accuracy_score(targets, predictions)),
            )
        )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    return history
