"""Deterministic Fashion-MNIST data loading."""

from __future__ import annotations

import random
from collections.abc import Sized
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets as torchvision_datasets  # type: ignore[import-untyped]
from torchvision import transforms

from lab06.src.config import LabConfig


@dataclass(frozen=True)
class DatasetSources:
    """Source datasets before the train/validation split."""

    full_train: Dataset[Any]
    test: Dataset[Any]


@dataclass(frozen=True)
class LoaderBundle:
    """Data loaders and the deterministic split indices used to build them."""

    train: DataLoader[Any]
    validation: DataLoader[Any]
    test: DataLoader[Any]
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _fashion_mnist_sources(config: LabConfig) -> DatasetSources:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ]
    )
    return DatasetSources(
        full_train=torchvision_datasets.FashionMNIST(
            root=config.paths.data_dir,
            train=True,
            download=True,
            transform=transform,
        ),
        test=torchvision_datasets.FashionMNIST(
            root=config.paths.data_dir,
            train=False,
            download=True,
            transform=transform,
        ),
    )


def create_dataloaders(
    config: LabConfig,
    *,
    batch_size: int | None = None,
    num_workers: int | None = None,
    datasets: DatasetSources | None = None,
) -> LoaderBundle:
    """Create deterministic train, validation, and test loaders."""
    sources = datasets if datasets is not None else _fashion_mnist_sources(config)
    expected_size = config.data.train_size + config.data.validation_size
    if len(cast(Sized, sources.full_train)) != expected_size:
        raise ValueError(
            "full_train size does not match configured train and validation sizes"
        )

    split_generator = torch.Generator().manual_seed(config.seed)
    train_dataset, validation_dataset = random_split(
        sources.full_train,
        [config.data.train_size, config.data.validation_size],
        generator=split_generator,
    )
    if not isinstance(train_dataset, Subset) or not isinstance(
        validation_dataset, Subset
    ):
        raise TypeError("random_split did not return subset datasets")

    effective_batch_size = batch_size or config.training.batch_size
    effective_workers = (
        config.training.num_workers if num_workers is None else num_workers
    )
    if effective_batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if effective_workers < 0:
        raise ValueError("num_workers must be non-negative")

    loader_generator = torch.Generator().manual_seed(config.seed)
    common: dict[str, Any] = {
        "batch_size": effective_batch_size,
        "num_workers": effective_workers,
        "worker_init_fn": _seed_worker,
        "pin_memory": False,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=loader_generator,
        **common,
    )
    validation_loader = DataLoader(validation_dataset, shuffle=False, **common)
    test_loader = DataLoader(sources.test, shuffle=False, **common)
    return LoaderBundle(
        train=train_loader,
        validation=validation_loader,
        test=test_loader,
        train_indices=tuple(int(index) for index in train_dataset.indices),
        validation_indices=tuple(int(index) for index in validation_dataset.indices),
    )
