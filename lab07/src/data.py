"""Deterministic Fashion-MNIST loading for Lab 7."""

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

from lab07.src.config import LabConfig


@dataclass(frozen=True)
class DatasetSources:
    """Datasets before the deterministic train-validation split."""

    full_train: Dataset[Any]
    test: Dataset[Any]


@dataclass(frozen=True)
class LoaderBundle:
    """DataLoaders and the indices proving the split."""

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
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _sources(config: LabConfig) -> DatasetSources:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ]
    )
    return DatasetSources(
        full_train=torchvision_datasets.FashionMNIST(
            config.paths.data_dir,
            train=True,
            download=True,
            transform=transform,
        ),
        test=torchvision_datasets.FashionMNIST(
            config.paths.data_dir,
            train=False,
            download=True,
            transform=transform,
        ),
    )


def create_dataloaders(
    config: LabConfig,
    *,
    batch_size: int | None = None,
    datasets: DatasetSources | None = None,
) -> LoaderBundle:
    """Build deterministic loaders for real or injected datasets."""
    sources = datasets or _sources(config)
    expected = config.data.train_size + config.data.validation_size
    if len(cast(Sized, sources.full_train)) != expected:
        raise ValueError("full_train size does not match configured split sizes")

    split_generator = torch.Generator().manual_seed(config.seed)
    train, validation = random_split(
        sources.full_train,
        [config.data.train_size, config.data.validation_size],
        generator=split_generator,
    )
    if not isinstance(train, Subset) or not isinstance(validation, Subset):
        raise TypeError("random_split did not return Subset instances")

    size = batch_size or config.training.batch_size
    common: dict[str, Any] = {
        "batch_size": size,
        "num_workers": config.training.num_workers,
        "worker_init_fn": _seed_worker,
        "pin_memory": False,
    }
    shuffle_generator = torch.Generator().manual_seed(config.seed)
    return LoaderBundle(
        train=DataLoader(
            train,
            shuffle=True,
            generator=shuffle_generator,
            **common,
        ),
        validation=DataLoader(validation, shuffle=False, **common),
        test=DataLoader(sources.test, shuffle=False, **common),
        train_indices=tuple(int(index) for index in train.indices),
        validation_indices=tuple(int(index) for index in validation.indices),
    )
