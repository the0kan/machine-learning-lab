"""Deterministic log-Mel feature extraction without optional audio packages."""

from __future__ import annotations

import math

import torch
from torch import nn

from project.src.config import AudioConfig


def hz_to_mel(frequency_hz: torch.Tensor) -> torch.Tensor:
    """Convert Hertz to the HTK Mel scale."""
    return 2595.0 * torch.log10(1.0 + frequency_hz / 700.0)


def mel_to_hz(frequency_mel: torch.Tensor) -> torch.Tensor:
    """Convert the HTK Mel scale to Hertz."""
    return 700.0 * (torch.pow(10.0, frequency_mel / 2595.0) - 1.0)


def mel_filter_bank(config: AudioConfig) -> torch.Tensor:
    """Return a triangular Mel bank with shape ``n_mels x n_fft_bins``."""
    fft_frequencies = torch.linspace(0.0, config.sample_rate / 2, config.n_fft // 2 + 1)
    mel_limits = hz_to_mel(torch.tensor([config.f_min, config.f_max]))
    mel_points = torch.linspace(mel_limits[0], mel_limits[1], config.n_mels + 2)
    hz_points = mel_to_hz(mel_points)

    left = hz_points[:-2, None]
    center = hz_points[1:-1, None]
    right = hz_points[2:, None]
    rising = (fft_frequencies[None, :] - left) / (center - left).clamp_min(1e-12)
    falling = (right - fft_frequencies[None, :]) / (right - center).clamp_min(1e-12)
    filters = torch.minimum(rising, falling).clamp_min(0.0)
    return filters / filters.sum(dim=1, keepdim=True).clamp_min(1e-12)


class LogMelExtractor(nn.Module):
    """Convert fixed-rate waveforms into normalized log-Mel spectrograms."""

    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.config = config
        self.register_buffer(
            "window", torch.hann_window(config.n_fft), persistent=False
        )
        self.register_buffer("filters", mel_filter_bank(config), persistent=False)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return ``1 x mel x time`` or ``batch x 1 x mel x time`` features."""
        single = waveform.ndim == 1
        if single:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError("waveform must have shape samples or batch x samples")

        spectrum = torch.stft(
            waveform,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.n_fft,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power = spectrum.abs().square()
        mel_power = torch.einsum("mf,bft->bmt", self.filters, power)
        features = torch.log(mel_power.clamp_min(1e-6))
        mean = features.mean(dim=(-2, -1), keepdim=True)
        standard_deviation = features.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        features = ((features - mean) / standard_deviation).unsqueeze(1)
        return features[0] if single else features


def expected_frames(config: AudioConfig) -> int:
    """Return the centered-STFT frame count for one configured clip."""
    samples = math.floor(config.sample_rate * config.duration_seconds)
    return 1 + samples // config.hop_length
