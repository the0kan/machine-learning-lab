from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from lab06.src.config import load_config
from lab06.src.data import DatasetSources, create_dataloaders, seed_everything
from lab06.src.model import CNNClassifier, trainable_parameter_count

CONFIG_TEXT = """
seed: 42
device: cpu
paths:
  data_dir: data
  results_dir: lab06/results
  checkpoint_dir: lab06/checkpoints
  mlflow_dir: lab06/mlruns
training:
  epochs: 5
  batch_size: 128
  num_workers: 0
  learning_rate: 0.001
  optimizer: adam
  momentum: 0.9
  scheduler: cosine
  accumulation_steps: 1
data:
  train_size: 16
  validation_size: 4
studies:
  worker_counts: [0, 1, 2, 4, 8]
  batch_sizes: [32, 64, 128, 256, 512]
  schedulers: [step, cosine, plateau]
  optimizers: [sgd, adam]
  batch_epochs: 5
  comparison_epochs: 10
  resume_epochs: 6
  interrupt_epoch: 3
  accumulation_batch_size: 64
  accumulation_steps: 4
  reference_batch_size: 256
profiler:
  wait_steps: 0
  warmup_steps: 0
  active_steps: 1
mlflow:
  experiment_name: lab06-fashion-mnist
"""


def _config_file(tmp_path: Path, text: str = CONFIG_TEXT) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _datasets() -> DatasetSources:
    images = torch.arange(20 * 28 * 28, dtype=torch.float32).reshape(20, 1, 28, 28)
    labels = torch.arange(20) % 10
    test_images = torch.zeros(6, 1, 28, 28)
    test_labels = torch.arange(6) % 10
    return DatasetSources(
        full_train=TensorDataset(images, labels),
        test=TensorDataset(test_images, test_labels),
    )


def test_cnn_matches_lab3_shape_and_parameter_count() -> None:
    model = CNNClassifier()

    output = model(torch.zeros(4, 1, 28, 28))

    assert output.shape == (4, 10)
    assert trainable_parameter_count(model) == 20_490


def test_load_config_parses_required_study_grids(tmp_path: Path) -> None:
    config = load_config(_config_file(tmp_path))

    assert config.seed == 42
    assert config.training.batch_size == 128
    assert config.studies.worker_counts == (0, 1, 2, 4, 8)
    assert config.studies.batch_sizes == (32, 64, 128, 256, 512)
    assert config.studies.schedulers == ("step", "cosine", "plateau")
    assert config.studies.optimizers == ("sgd", "adam")


def test_load_config_rejects_non_positive_batch_size(tmp_path: Path) -> None:
    invalid = CONFIG_TEXT.replace("batch_size: 128", "batch_size: 0", 1)

    with pytest.raises(ValueError, match="batch_size"):
        load_config(_config_file(tmp_path, invalid))


def test_seed_everything_repeats_torch_random_values() -> None:
    seed_everything(7)
    first = torch.rand(3)
    seed_everything(7)
    second = torch.rand(3)

    assert torch.equal(first, second)


def test_dataloader_split_is_deterministic_and_honors_overrides(
    tmp_path: Path,
) -> None:
    config = load_config(_config_file(tmp_path))
    sources = _datasets()

    first = create_dataloaders(
        config,
        batch_size=4,
        num_workers=2,
        datasets=sources,
    )
    second = create_dataloaders(
        config,
        batch_size=4,
        num_workers=2,
        datasets=sources,
    )

    assert first.train.batch_size == 4
    assert first.train.num_workers == 2
    assert first.train_indices == second.train_indices
    assert first.validation_indices == second.validation_indices
    assert set(first.train_indices).isdisjoint(first.validation_indices)
    assert len(first.train.dataset) == 16
    assert len(first.validation.dataset) == 4
    assert len(first.test.dataset) == 6
