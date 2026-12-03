import torch

from lab07.src.models import TeacherCNN, parameter_count
from lab07.src.structured import structured_prune_filters


def test_structured_pruning_physically_removes_low_norm_filters() -> None:
    teacher = TeacherCNN()
    with torch.no_grad():
        for channel in range(teacher.conv1.out_channels):
            teacher.conv1.weight[channel].fill_(float(channel + 1))

    pruned = structured_prune_filters(teacher, 0.5)

    assert pruned.channels == (16, 32, 64)
    assert parameter_count(pruned) == 476_474
    assert parameter_count(pruned) < parameter_count(teacher)
    assert torch.equal(pruned.conv1.weight, teacher.conv1.weight[16:])
    assert pruned(torch.zeros(2, 1, 28, 28)).shape == (2, 10)


def test_structured_pruning_rejects_invalid_amount() -> None:
    teacher = TeacherCNN()

    for amount in (-0.1, 1.0):
        try:
            structured_prune_filters(teacher, amount)
        except ValueError as error:
            assert "amount" in str(error)
        else:
            raise AssertionError("invalid pruning amount was accepted")
