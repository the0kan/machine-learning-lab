from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from project.src.training import (
    CachedSpectrogramDataset,
    evaluate,
    fit,
    fit_fixed_epochs,
    spec_augment,
)


def test_spec_augment_is_seeded_and_shape_preserving() -> None:
    feature = torch.ones(1, 16, 20)
    first = spec_augment(feature, torch.Generator().manual_seed(7))
    second = spec_augment(feature, torch.Generator().manual_seed(7))

    assert first.shape == feature.shape
    assert torch.equal(first, second)
    assert not torch.equal(first, feature)


def test_tiny_training_pipeline_can_learn_separable_examples(tmp_path: Path) -> None:
    features = np.zeros((20, 1, 8, 8), dtype=np.float32)
    targets = np.asarray([0] * 10 + [1] * 10)
    features[:10, :, :4, :] = 2.0
    features[10:, :, 4:, :] = 2.0
    training = CachedSpectrogramDataset(features, targets, training=False, seed=42)
    loader = DataLoader(training, batch_size=4, shuffle=True)
    model = nn.Sequential(nn.Flatten(), nn.Linear(64, 2))
    checkpoint = tmp_path / "tiny.pt"

    result = fit(
        model,
        loader,
        loader,
        epochs=20,
        learning_rate=0.05,
        weight_decay=0.0,
        patience=5,
        checkpoint_path=checkpoint,
        device=torch.device("cpu"),
        classes=2,
    )
    _, accuracy, macro_f1, _, _ = evaluate(
        model,
        loader,
        nn.CrossEntropyLoss(label_smoothing=0.05),
        torch.device("cpu"),
        classes=2,
    )

    assert checkpoint.is_file()
    assert result.best_macro_f1 == 1.0
    assert accuracy == 1.0
    assert macro_f1 == 1.0


def test_fixed_epoch_training_saves_exact_final_checkpoint(tmp_path: Path) -> None:
    features = np.zeros((8, 1, 4, 4), dtype=np.float32)
    targets = np.asarray([0] * 4 + [1] * 4)
    features[:4, :, :2, :] = 1.0
    features[4:, :, 2:, :] = 1.0
    dataset = CachedSpectrogramDataset(features, targets, training=False, seed=3)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    model = nn.Sequential(nn.Flatten(), nn.Linear(16, 2))
    checkpoint = tmp_path / "final.pt"

    history = fit_fixed_epochs(
        model,
        loader,
        epochs=3,
        learning_rate=0.05,
        weight_decay=0.0,
        checkpoint_path=checkpoint,
        device=torch.device("cpu"),
    )

    assert [row.epoch for row in history] == [1, 2, 3]
    assert checkpoint.is_file()
