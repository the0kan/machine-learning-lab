import torch

from project.src.config import AudioConfig
from project.src.features import LogMelExtractor, expected_frames, mel_filter_bank
from project.src.models import (
    CompactSoundCNN,
    estimated_fp32_size_bytes,
    parameter_count,
)


def _audio_config() -> AudioConfig:
    return AudioConfig(
        sample_rate=8000,
        duration_seconds=1.0,
        n_fft=256,
        hop_length=128,
        n_mels=24,
        f_min=20.0,
        f_max=4000.0,
    )


def test_log_mel_shape_and_normalization() -> None:
    config = _audio_config()
    extractor = LogMelExtractor(config)
    waveform = torch.sin(torch.linspace(0, 100, config.sample_rate))

    features = extractor(waveform)

    assert features.shape == (1, config.n_mels, expected_frames(config))
    assert torch.isfinite(features).all()
    assert abs(float(features.mean())) < 1e-5
    assert abs(float(features.std()) - 1.0) < 1e-4


def test_mel_filters_are_nonnegative_and_normalized() -> None:
    filters = mel_filter_bank(_audio_config())

    assert (filters >= 0).all()
    assert torch.allclose(filters.sum(dim=1), torch.ones(filters.shape[0]))


def test_compact_cnn_output_and_size_gate() -> None:
    model = CompactSoundCNN(classes=20)
    logits = model(torch.zeros(2, 1, 64, 216))

    assert logits.shape == (2, 20)
    assert parameter_count(model) < 1_000_000
    assert estimated_fp32_size_bytes(model) < 5 * 1024 * 1024
