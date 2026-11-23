"""Lab 3's best Fashion-MNIST model reused for Lab 6."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn


class CNNClassifier(nn.Module):
    """Two-convolution Fashion-MNIST classifier from Lab 3."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return ten class logits for normalized input images."""
        return cast(torch.Tensor, self.classifier(self.features(images)))


def trainable_parameter_count(model: nn.Module) -> int:
    """Count trainable scalar parameters."""
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
