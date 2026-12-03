"""Magnitude-pruning masks and fixed-mask enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import nn


def prunable_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    """Return convolutional and linear weight parameters by full name."""
    parameters: dict[str, nn.Parameter] = {}
    for module_name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            name = f"{module_name}.weight" if module_name else "weight"
            parameters[name] = cast(nn.Parameter, module.weight)
    return parameters


def _validate_sparsity(sparsity: float) -> None:
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")


def global_magnitude_masks(
    model: nn.Module,
    sparsity: float,
) -> dict[str, torch.Tensor]:
    """Mask the globally smallest absolute convolutional and linear weights."""
    _validate_sparsity(sparsity)
    parameters = prunable_parameters(model)
    flat = torch.cat(
        [parameter.detach().abs().reshape(-1) for parameter in parameters.values()]
    )
    prune_count = round(flat.numel() * sparsity)
    global_mask = torch.ones_like(flat)
    if prune_count:
        smallest = torch.argsort(flat)[:prune_count]
        global_mask[smallest] = 0

    masks: dict[str, torch.Tensor] = {}
    offset = 0
    for name, parameter in parameters.items():
        size = parameter.numel()
        masks[name] = global_mask[offset : offset + size].reshape_as(parameter)
        offset += size
    return masks


def layerwise_magnitude_masks(
    model: nn.Module,
    sparsity: float,
) -> dict[str, torch.Tensor]:
    """Mask the smallest absolute weights independently in every layer."""
    _validate_sparsity(sparsity)
    masks: dict[str, torch.Tensor] = {}
    for name, parameter in prunable_parameters(model).items():
        flat = parameter.detach().abs().reshape(-1)
        prune_count = round(flat.numel() * sparsity)
        mask = torch.ones_like(flat)
        if prune_count:
            mask[torch.argsort(flat)[:prune_count]] = 0
        masks[name] = mask.reshape_as(parameter)
    return masks


@dataclass(frozen=True)
class FixedMasker:
    """Keep selected parameters zero during fine-tuning."""

    masks: dict[str, torch.Tensor]

    def apply(self, model: nn.Module) -> None:
        """Multiply parameters by their fixed binary masks."""
        parameters = dict(model.named_parameters())
        with torch.no_grad():
            for name, mask in self.masks.items():
                if name not in parameters:
                    raise KeyError(f"masked parameter not found: {name}")
                parameters[name].mul_(mask.to(parameters[name].device))

    def mask_gradients(self, model: nn.Module) -> None:
        """Multiply existing gradients by their fixed binary masks."""
        parameters = dict(model.named_parameters())
        for name, mask in self.masks.items():
            parameter = parameters[name]
            if parameter.grad is not None:
                parameter.grad.mul_(mask.to(parameter.grad.device))


def model_sparsity(model: nn.Module) -> float:
    """Return the observed zero fraction across prunable weights."""
    parameters = prunable_parameters(model).values()
    total = sum(parameter.numel() for parameter in parameters)
    if total == 0:
        raise ValueError("model has no prunable parameters")
    zeros = sum(int((parameter.detach() == 0).sum().item()) for parameter in parameters)
    return zeros / total
