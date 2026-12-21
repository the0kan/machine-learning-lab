"""Deterministic waveform perturbations for robustness evaluation."""

from __future__ import annotations

import torch


def add_white_noise_at_snr(
    waveform: torch.Tensor, snr_db: float, *, generator: torch.Generator
) -> torch.Tensor:
    """Add zero-mean white noise at a requested signal-to-noise ratio."""
    signal_rms = waveform.square().mean().sqrt().clamp_min(1e-8)
    noise = torch.randn(waveform.shape, generator=generator, dtype=waveform.dtype)
    noise = noise - noise.mean()
    noise_rms = noise.square().mean().sqrt().clamp_min(1e-8)
    desired_noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    return (waveform + noise * (desired_noise_rms / noise_rms)).clamp(-1.0, 1.0)


def zero_padded_time_shift(waveform: torch.Tensor, samples: int) -> torch.Tensor:
    """Shift right without wrapping the end of the clip to the beginning."""
    if samples < 0 or samples >= waveform.numel():
        raise ValueError("samples must be in [0, waveform length)")
    if samples == 0:
        return waveform.clone()
    shifted = torch.zeros_like(waveform)
    shifted[samples:] = waveform[:-samples]
    return shifted


def apply_condition(
    waveform: torch.Tensor,
    condition: str,
    *,
    sample_rate: int,
    generator: torch.Generator,
) -> torch.Tensor:
    if condition == "clean":
        return waveform
    if condition == "noise_20db":
        return add_white_noise_at_snr(waveform, 20.0, generator=generator)
    if condition == "noise_10db":
        return add_white_noise_at_snr(waveform, 10.0, generator=generator)
    if condition == "time_shift_500ms":
        return zero_padded_time_shift(waveform, round(sample_rate * 0.5))
    if condition == "quiet_25_percent":
        return waveform * 0.25
    raise ValueError(f"unknown robustness condition: {condition}")
