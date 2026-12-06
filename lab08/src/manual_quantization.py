"""Manual symmetric quantization used for the Lab 8 error analysis."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class QuantizationResult:
    """Quantized values and reconstruction error for one tensor."""

    bits: int
    per_channel: bool
    channel_axis: int
    qmin: int
    qmax: int
    zero_point: int
    scale: torch.Tensor
    quantized: torch.Tensor
    reconstructed: torch.Tensor
    mse: float


def symmetric_quantize(
    tensor: torch.Tensor,
    *,
    bits: int,
    per_channel: bool,
    channel_axis: int = 0,
) -> QuantizationResult:
    """Quantize and reconstruct a tensor with signed symmetric scaling."""
    if bits not in {2, 4, 8}:
        raise ValueError("bits must be one of 2, 4, or 8")
    if tensor.numel() == 0:
        raise ValueError("tensor must not be empty")
    if not 0 <= channel_axis < tensor.ndim:
        raise ValueError("channel_axis is outside the tensor dimensions")

    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax
    if per_channel:
        reduction_dims = tuple(
            dimension for dimension in range(tensor.ndim) if dimension != channel_axis
        )
        maximum = tensor.detach().abs().amax(dim=reduction_dims)
        scale = maximum / qmax
        broadcast_shape = [1] * tensor.ndim
        broadcast_shape[channel_axis] = tensor.shape[channel_axis]
        broadcast_scale = scale.reshape(broadcast_shape)
    else:
        scale = tensor.detach().abs().max() / qmax
        broadcast_scale = scale

    safe_scale = torch.where(
        broadcast_scale == 0,
        torch.ones_like(broadcast_scale),
        broadcast_scale,
    )
    quantized = torch.round(tensor / safe_scale).clamp(qmin, qmax).to(torch.int32)
    reconstructed = quantized.to(tensor.dtype) * safe_scale
    mse = float(torch.mean((tensor - reconstructed) ** 2).item())
    return QuantizationResult(
        bits=bits,
        per_channel=per_channel,
        channel_axis=channel_axis,
        qmin=qmin,
        qmax=qmax,
        zero_point=0,
        scale=scale,
        quantized=quantized,
        reconstructed=reconstructed,
        mse=mse,
    )
