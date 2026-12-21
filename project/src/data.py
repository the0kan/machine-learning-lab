"""ESC-50 metadata validation, waveform loading, and dataset construction."""

from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile  # type: ignore[import-untyped]
from scipy.signal import resample_poly  # type: ignore[import-untyped]
from torch.utils.data import Dataset

from project.src.config import AudioConfig
from project.src.features import LogMelExtractor


@dataclass(frozen=True)
class ClipRecord:
    filename: str
    fold: int
    category: str
    target: int


@dataclass(frozen=True)
class SubsetAudit:
    total_clips: int
    clips_per_class: dict[str, int]
    clips_per_fold: dict[int, int]
    clips_per_class_fold: dict[str, dict[int, int]]


def load_subset_records(
    metadata_csv: Path, classes: tuple[str, ...]
) -> list[ClipRecord]:
    """Read only selected ESC-50 categories and assign stable target indices."""
    if not metadata_csv.is_file():
        raise FileNotFoundError(metadata_csv)
    class_to_target = {category: index for index, category in enumerate(classes)}
    with metadata_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"filename", "fold", "category"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"metadata must contain columns {sorted(required)}")
        records = [
            ClipRecord(
                filename=row["filename"],
                fold=int(row["fold"]),
                category=row["category"],
                target=class_to_target[row["category"]],
            )
            for row in reader
            if row["category"] in class_to_target
        ]
    if len({record.filename for record in records}) != len(records):
        raise ValueError("selected metadata contains duplicate filenames")
    return sorted(
        records, key=lambda record: (record.fold, record.target, record.filename)
    )


def audit_subset(records: list[ClipRecord], classes: tuple[str, ...]) -> SubsetAudit:
    """Verify class coverage and within-class balance over five folds."""
    class_counts = Counter(record.category for record in records)
    fold_counts = Counter(record.fold for record in records)
    class_fold = {
        category: Counter(
            record.fold for record in records if record.category == category
        )
        for category in classes
    }
    if set(class_counts) != set(classes):
        raise ValueError("every configured class must contain records")
    if set(fold_counts) != {1, 2, 3, 4, 5}:
        raise ValueError("selected records must contain ESC-50 folds 1 through 5")
    if any(class_counts[category] < 40 for category in classes):
        raise ValueError("every selected class must contain at least 40 clips")
    if any(class_counts[category] % 5 for category in classes):
        raise ValueError("every class count must be divisible across five folds")
    if len(records) % 5 or any(
        fold_counts[fold] != len(records) // 5 for fold in range(1, 6)
    ):
        raise ValueError("every fold must contain the same number of clips")
    if any(
        class_fold[category][fold] != class_counts[category] // 5
        for category in classes
        for fold in range(1, 6)
    ):
        raise ValueError("every class must be evenly distributed over five folds")
    return SubsetAudit(
        total_clips=len(records),
        clips_per_class=dict(class_counts),
        clips_per_fold=dict(fold_counts),
        clips_per_class_fold={
            category: dict(counts) for category, counts in class_fold.items()
        },
    )


def split_records(
    records: list[ClipRecord], validation_fold: int
) -> tuple[list[ClipRecord], list[ClipRecord]]:
    """Split on the official fold and assert that filenames do not leak."""
    if validation_fold not in {1, 2, 3, 4, 5}:
        raise ValueError("validation_fold must be in 1..5")
    training = [record for record in records if record.fold != validation_fold]
    validation = [record for record in records if record.fold == validation_fold]
    overlap = {record.filename for record in training} & {
        record.filename for record in validation
    }
    if overlap:
        raise ValueError("training and validation filenames overlap")
    return training, validation


def load_waveform_unbounded(path: Path, config: AudioConfig) -> torch.Tensor:
    """Load, normalize, and resample a WAV file without changing duration."""
    source_rate, raw = wavfile.read(path)
    if raw.ndim == 2:
        raw = raw.mean(axis=1)
    if np.issubdtype(raw.dtype, np.integer):
        limit = max(abs(np.iinfo(raw.dtype).min), np.iinfo(raw.dtype).max)
        audio = raw.astype(np.float32) / float(limit)
    else:
        audio = raw.astype(np.float32)
    if source_rate != config.sample_rate:
        common = math.gcd(int(source_rate), config.sample_rate)
        audio = resample_poly(
            audio,
            config.sample_rate // common,
            int(source_rate) // common,
        ).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(audio)).float()


def pad_or_crop_waveform(waveform: torch.Tensor, config: AudioConfig) -> torch.Tensor:
    """Return one fixed-duration waveform for feature extraction."""
    audio = waveform.detach().cpu().numpy()

    expected_samples = round(config.sample_rate * config.duration_seconds)
    if len(audio) < expected_samples:
        audio = np.pad(audio, (0, expected_samples - len(audio)))
    else:
        audio = audio[:expected_samples]
    return torch.from_numpy(np.ascontiguousarray(audio)).float()


def load_waveform(path: Path, config: AudioConfig) -> torch.Tensor:
    """Load, normalize, resample, and pad/crop one WAV file."""
    return pad_or_crop_waveform(load_waveform_unbounded(path, config), config)


def augment_waveform(
    waveform: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """Apply conservative time shift, gain, and additive-noise augmentation."""
    max_shift = max(1, waveform.numel() // 10)
    shift = int(torch.randint(-max_shift, max_shift + 1, (1,), generator=generator))
    gain = float(torch.empty(1).uniform_(0.8, 1.2, generator=generator))
    noise_scale = float(torch.empty(1).uniform_(0.0, 0.01, generator=generator))
    noise = torch.randn(waveform.shape, generator=generator, dtype=waveform.dtype)
    return (torch.roll(waveform, shifts=shift) * gain + noise * noise_scale).clamp(
        -1.0, 1.0
    )


class ESC50SubsetDataset(Dataset[tuple[torch.Tensor, int]]):
    """Lazy waveform and log-Mel dataset for selected ESC-50 clips."""

    def __init__(
        self,
        records: list[ClipRecord],
        audio_dir: Path,
        extractor: LogMelExtractor,
        *,
        training: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.audio_dir = audio_dir
        self.extractor = extractor
        self.training = training
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        waveform = load_waveform(
            self.audio_dir / record.filename, self.extractor.config
        )
        if self.training:
            waveform = augment_waveform(waveform, self.generator)
        return self.extractor(waveform), record.target
