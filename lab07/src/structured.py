"""Physical convolution-filter removal for structured pruning."""

from __future__ import annotations

import torch
from torch import nn

from lab07.src.models import CompressionCNN


def _kept_filters(layer: nn.Conv2d, amount: float) -> torch.Tensor:
    keep_count = max(1, round(layer.out_channels * (1.0 - amount)))
    norms = layer.weight.detach().flatten(start_dim=1).norm(p=2, dim=1)
    return torch.topk(norms, k=keep_count, largest=True).indices.sort().values


def structured_prune_filters(
    model: CompressionCNN,
    amount: float,
) -> CompressionCNN:
    """Remove low-L2 convolution filters and repair downstream dimensions."""
    if not 0.0 <= amount < 1.0:
        raise ValueError("structured pruning amount must be in [0, 1)")

    keep1 = _kept_filters(model.conv1, amount)
    keep2 = _kept_filters(model.conv2, amount)
    keep3 = _kept_filters(model.conv3, amount)
    channels = (int(keep1.numel()), int(keep2.numel()), int(keep3.numel()))
    first_parameter = next(model.parameters())
    pruned = CompressionCNN(channels, model.hidden_features).to(
        device=first_parameter.device,
        dtype=first_parameter.dtype,
    )
    if any(
        layer.bias is None
        for layer in (
            model.conv1,
            model.conv2,
            model.conv3,
            pruned.conv1,
            pruned.conv2,
            pruned.conv3,
        )
    ):
        raise ValueError("structured pruning requires convolution biases")

    spatial_indices = (
        keep3[:, None] * 49
        + torch.arange(49, device=keep3.device, dtype=keep3.dtype)[None, :]
    ).reshape(-1)
    with torch.no_grad():
        pruned.conv1.weight.copy_(model.conv1.weight[keep1])
        assert pruned.conv1.bias is not None and model.conv1.bias is not None
        pruned.conv1.bias.copy_(model.conv1.bias[keep1])
        pruned.conv2.weight.copy_(model.conv2.weight[keep2][:, keep1])
        assert pruned.conv2.bias is not None and model.conv2.bias is not None
        pruned.conv2.bias.copy_(model.conv2.bias[keep2])
        pruned.conv3.weight.copy_(model.conv3.weight[keep3][:, keep2])
        assert pruned.conv3.bias is not None and model.conv3.bias is not None
        pruned.conv3.bias.copy_(model.conv3.bias[keep3])
        pruned.fc1.weight.copy_(model.fc1.weight[:, spatial_indices])
        pruned.fc1.bias.copy_(model.fc1.bias)
        pruned.fc2.weight.copy_(model.fc2.weight)
        pruned.fc2.bias.copy_(model.fc2.bias)
    return pruned
