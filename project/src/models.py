"""Compact spectrogram CNN for HearSafe."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torch.ao.quantization import DeQuantStub, QuantStub


class CompactSoundCNN(nn.Module):
    """Small CNN whose FP32 state is designed to remain below 5 MB."""

    def __init__(
        self,
        channels: tuple[int, int, int] = (16, 32, 64),
        hidden_features: int = 64,
        dropout: float = 0.2,
        classes: int = 10,
    ) -> None:
        super().__init__()
        first, second, third = channels
        self.quant = QuantStub()
        self.features = nn.Sequential(
            nn.Conv2d(1, first, 3, padding=1, bias=False),
            nn.BatchNorm2d(first),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(first, second, 3, padding=1, bias=False),
            nn.BatchNorm2d(second),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(second, third, 3, padding=1, bias=False),
            nn.BatchNorm2d(third),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(third * 4 * 4, hidden_features),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(hidden_features, classes),
        )
        self.dequant = DeQuantStub()

    def forward(self, spectrograms: torch.Tensor) -> torch.Tensor:
        """Return unnormalized logits for the configured sound classes."""
        spectrograms = self.quant(spectrograms)
        logits = self.classifier(self.features(spectrograms))
        return cast(torch.Tensor, self.dequant(logits))

    def fuse_for_quantization(self) -> None:
        """Fuse inference modules before post-training static quantization."""
        torch.ao.quantization.fuse_modules(
            self.features,
            [["0", "1", "2"], ["4", "5", "6"], ["8", "9", "10"]],
            inplace=True,
        )
        torch.ao.quantization.fuse_modules(self.classifier, [["1", "2"]], inplace=True)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def estimated_fp32_size_bytes(model: nn.Module) -> int:
    """Estimate tensor storage before serialization overhead."""
    return sum(
        tensor.numel() * tensor.element_size() for tensor in model.state_dict().values()
    )
