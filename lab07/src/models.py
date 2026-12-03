"""Teacher and student CNNs for Fashion-MNIST compression studies."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn


class CompressionCNN(nn.Module):
    """CNN with configurable channels and hidden width."""

    def __init__(self, channels: tuple[int, int, int], hidden_features: int) -> None:
        super().__init__()
        first, second, third = channels
        self.channels = channels
        self.hidden_features = hidden_features
        self.conv1 = nn.Conv2d(1, first, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(first, second, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(second, third, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.fc1 = nn.Linear(third * 7 * 7, hidden_features)
        self.fc2 = nn.Linear(hidden_features, 10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return logits for ten Fashion-MNIST classes."""
        features = torch.relu(self.conv1(images))
        features = self.pool(torch.relu(self.conv2(features)))
        features = self.pool(torch.relu(self.conv3(features)))
        features = torch.flatten(features, start_dim=1)
        features = torch.relu(self.fc1(features))
        return cast(torch.Tensor, self.fc2(features))


class TeacherCNN(CompressionCNN):
    """Oversized teacher with approximately one million parameters."""

    def __init__(self) -> None:
        super().__init__((32, 64, 128), 144)


class StudentCNN(CompressionCNN):
    """Compact student with approximately one hundred thousand parameters."""

    def __init__(self) -> None:
        super().__init__((16, 32, 48), 32)


def parameter_count(model: nn.Module) -> int:
    """Return the number of trainable scalar parameters."""
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
