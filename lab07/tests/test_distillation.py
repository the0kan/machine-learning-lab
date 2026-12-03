from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lab07.src.distillation import distillation_loss, fit_distilled


def _loader() -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    images = torch.rand(12, 1, 2, 2)
    labels = torch.arange(12) % 2
    return DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)


def test_identical_logits_reduce_to_weighted_cross_entropy() -> None:
    logits = torch.tensor([[2.0, -1.0], [-0.5, 1.5]])
    labels = torch.tensor([0, 1])
    cross_entropy = nn.CrossEntropyLoss()(logits, labels)

    loss = distillation_loss(
        logits,
        logits,
        labels,
        temperature=4.0,
        alpha=0.5,
    )

    assert loss.item() == pytest.approx((0.5 * cross_entropy).item(), abs=1e-6)


def test_distilled_fit_updates_student_only_and_saves_checkpoint(
    tmp_path: Path,
) -> None:
    torch.manual_seed(9)
    teacher = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    student = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    teacher_before = {
        name: parameter.detach().clone()
        for name, parameter in teacher.named_parameters()
    }

    result = fit_distilled(
        student,
        teacher,
        train_loader=_loader(),
        validation_loader=_loader(),
        epochs=2,
        learning_rate=0.05,
        weight_decay=0.0,
        temperature=4.0,
        alpha=0.5,
        device=torch.device("cpu"),
        checkpoint_path=tmp_path / "distilled.pt",
    )

    assert [row.epoch for row in result.history] == [1, 2]
    assert result.checkpoint_path.is_file()
    assert all(parameter.grad is None for parameter in teacher.parameters())
    for name, parameter in teacher.named_parameters():
        assert torch.equal(parameter, teacher_before[name])
