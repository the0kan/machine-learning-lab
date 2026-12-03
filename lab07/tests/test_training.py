from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lab07.src.training import evaluate, fit


def _loader() -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    images = torch.tensor(
        [
            [[[0.0, 0.0], [0.0, 0.0]]],
            [[[1.0, 1.0], [1.0, 1.0]]],
            [[[0.1, 0.1], [0.1, 0.1]]],
            [[[0.9, 0.9], [0.9, 0.9]]],
        ]
    )
    labels = torch.tensor([0, 1, 0, 1])
    return DataLoader(TensorDataset(images, labels), batch_size=2, shuffle=False)


def test_evaluate_returns_sample_weighted_metrics() -> None:
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    with torch.no_grad():
        model[1].weight.zero_()
        model[1].bias.zero_()

    metrics = evaluate(model, _loader(), nn.CrossEntropyLoss(), torch.device("cpu"))

    assert metrics.samples == 4
    assert metrics.loss == pytest.approx(0.693147, abs=1e-5)
    assert metrics.accuracy == 0.5


def test_fit_trains_and_saves_best_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))

    result = fit(
        model,
        train_loader=_loader(),
        validation_loader=_loader(),
        epochs=2,
        learning_rate=0.1,
        device=torch.device("cpu"),
        checkpoint_path=tmp_path / "best.pt",
    )

    assert [row.epoch for row in result.history] == [1, 2]
    assert result.best_epoch in {1, 2}
    assert 0.0 <= result.best_validation_accuracy <= 1.0
    assert result.checkpoint_path.is_file()
