from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from project.src.config import AudioConfig
from project.src.data import ClipRecord, audit_subset, load_waveform, split_records

CLASSES = tuple(f"class_{index}" for index in range(20))


def _balanced_records() -> list[ClipRecord]:
    return [
        ClipRecord(
            filename=f"{category}-{fold}-{item}.wav",
            fold=fold,
            category=category,
            target=target,
        )
        for target, category in enumerate(CLASSES)
        for fold in range(1, 6)
        for item in range(8)
    ]


def test_subset_audit_and_official_split_are_balanced() -> None:
    records = _balanced_records()
    audit = audit_subset(records, CLASSES)
    training, validation = split_records(records, validation_fold=3)

    assert audit.total_clips == 800
    assert audit.clips_per_fold[3] == 160
    assert len(training) == 640
    assert len(validation) == 160
    assert {record.filename for record in training}.isdisjoint(
        record.filename for record in validation
    )


def test_subset_audit_rejects_missing_clip() -> None:
    with pytest.raises(ValueError, match="at least 40"):
        audit_subset(_balanced_records()[:-1], CLASSES)


def test_waveform_loader_resamples_and_pads(tmp_path: Path) -> None:
    source_rate = 8000
    time = np.arange(source_rate, dtype=np.float32) / source_rate
    waveform = (0.25 * np.sin(2 * np.pi * 440 * time) * 32767).astype(np.int16)
    path = tmp_path / "tone.wav"
    wavfile.write(path, source_rate, waveform)
    config = AudioConfig(
        sample_rate=16000,
        duration_seconds=2.0,
        n_fft=512,
        hop_length=256,
        n_mels=32,
        f_min=20.0,
        f_max=8000.0,
    )

    loaded = load_waveform(path, config)

    assert loaded.shape == (32000,)
    assert loaded.dtype.is_floating_point
    assert loaded.abs().max() <= 1.0
    assert loaded[-100:].abs().max() == 0.0
