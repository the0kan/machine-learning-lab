import math

import torch

from project.src.robustness import add_white_noise_at_snr, zero_padded_time_shift


def test_white_noise_matches_requested_snr() -> None:
    waveform = torch.sin(torch.linspace(0, 50, 20_000)) * 0.2
    noisy = add_white_noise_at_snr(
        waveform, 20.0, generator=torch.Generator().manual_seed(4)
    )
    noise = noisy - waveform
    measured = (
        20 * math.log10(float(waveform.square().mean() / noise.square().mean())) / 2
    )

    assert abs(measured - 20.0) < 0.2


def test_time_shift_uses_zeros_instead_of_wraparound() -> None:
    waveform = torch.arange(6, dtype=torch.float32)

    shifted = zero_padded_time_shift(waveform, 2)

    assert torch.equal(shifted, torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0, 3.0]))
