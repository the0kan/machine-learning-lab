import pytest
import torch

from lab08.src.manual_quantization import symmetric_quantize


def test_int8_symmetric_quantization_matches_hand_calculation() -> None:
    weights = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])

    result = symmetric_quantize(weights, bits=8, per_channel=False)

    assert result.qmin == -127
    assert result.qmax == 127
    assert result.zero_point == 0
    assert result.scale.item() == pytest.approx(1.0 / 127.0)
    assert torch.equal(result.quantized, torch.tensor([-127, -64, 0, 64, 127]))
    assert result.mse == pytest.approx(6.2000124e-06)


def test_lower_bit_width_increases_reconstruction_error() -> None:
    weights = torch.tensor([-1.0, -0.7, -0.2, 0.1, 0.55, 1.0])

    errors = [
        symmetric_quantize(weights, bits=bits, per_channel=False).mse
        for bits in (8, 4, 2)
    ]

    assert errors[0] < errors[1] < errors[2]


def test_per_channel_uses_independent_scales() -> None:
    weights = torch.tensor([[-1.0, 0.5], [-0.1, 0.05]])

    result = symmetric_quantize(
        weights,
        bits=4,
        per_channel=True,
        channel_axis=0,
    )

    assert result.scale.shape == (2,)
    assert torch.allclose(result.scale, torch.tensor([1.0 / 7.0, 0.1 / 7.0]))
    assert result.mse < symmetric_quantize(weights, bits=4, per_channel=False).mse


@pytest.mark.parametrize("bits", [1, 3, 9])
def test_only_manual_bit_widths_are_supported(bits: int) -> None:
    with pytest.raises(ValueError, match="bits must be one of"):
        symmetric_quantize(torch.ones(2), bits=bits, per_channel=False)
