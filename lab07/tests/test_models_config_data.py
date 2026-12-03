from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from lab07.src.config import load_config
from lab07.src.data import DatasetSources, create_dataloaders
from lab07.src.models import StudentCNN, TeacherCNN, parameter_count


def test_teacher_and_student_match_required_scale() -> None:
    teacher = TeacherCNN()
    student = StudentCNN()

    assert parameter_count(teacher) == 997_434
    assert parameter_count(student) == 94_298
    assert teacher(torch.zeros(3, 1, 28, 28)).shape == (3, 10)
    assert student(torch.zeros(3, 1, 28, 28)).shape == (3, 10)


def test_config_loads_manual_grids() -> None:
    config = load_config(Path("lab07/config.yaml"))

    assert config.seed == 42
    assert config.pruning.unstructured_sparsities == (0.0, 0.25, 0.5, 0.75, 0.9, 0.95)
    assert config.pruning.structured_amounts == (0.1, 0.25, 0.5)
    assert config.training.finetune_epochs == 3
    assert config.distillation.temperature == 4.0
    assert config.distillation.alpha == 0.5


def test_dataloaders_repeat_split_and_shuffle_order(tmp_path: Path) -> None:
    config = load_config(Path("lab07/config.yaml")).with_paths(data_dir=tmp_path)
    config = config.with_data_sizes(train_size=16, validation_size=4)
    images = torch.arange(20 * 28 * 28, dtype=torch.float32).reshape(20, 1, 28, 28)
    labels = torch.arange(20) % 10
    sources = DatasetSources(
        full_train=TensorDataset(images, labels),
        test=TensorDataset(images[:6], labels[:6]),
    )

    first = create_dataloaders(config, batch_size=4, datasets=sources)
    second = create_dataloaders(config, batch_size=4, datasets=sources)

    assert first.train_indices == second.train_indices
    assert first.validation_indices == second.validation_indices
    assert torch.equal(next(iter(first.train))[0], next(iter(second.train))[0])
    assert set(first.train_indices).isdisjoint(first.validation_indices)
