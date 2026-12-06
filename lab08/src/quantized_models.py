"""Dynamic and static quantization models for Lab 8."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from typing import cast

import torch
from torch import nn
from torch.ao import quantization

from lab07.src.models import CompressionCNN


class QuantizableCNN(nn.Module):
    """CompressionCNN equivalent with quantization boundaries and fuseable ReLUs."""

    def __init__(self, channels: tuple[int, int, int], hidden_features: int) -> None:
        super().__init__()
        first, second, third = channels
        self.channels = channels
        self.hidden_features = hidden_features
        self.quant = quantization.QuantStub()  # type: ignore[no-untyped-call]
        self.conv1 = nn.Conv2d(1, first, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(first, second, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.conv3 = nn.Conv2d(second, third, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.fc1 = nn.Linear(third * 7 * 7, hidden_features)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_features, 10)
        self.dequant = quantization.DeQuantStub()  # type: ignore[no-untyped-call]

    @classmethod
    def from_float(cls, model: CompressionCNN) -> QuantizableCNN:
        """Copy a trained CompressionCNN into its quantizable equivalent."""
        wrapped = cls(model.channels, model.hidden_features)
        wrapped.load_state_dict(model.state_dict(), strict=True)
        return wrapped

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return dequantized logits for ten Fashion-MNIST classes."""
        features = self.quant(images)
        features = self.relu1(self.conv1(features))
        features = self.pool(self.relu2(self.conv2(features)))
        features = self.pool(self.relu3(self.conv3(features)))
        features = torch.flatten(features, start_dim=1)
        features = self.relu4(self.fc1(features))
        return cast(torch.Tensor, self.dequant(self.fc2(features)))

    def fuse_model(self) -> None:
        """Fuse convolution/ReLU and linear/ReLU pairs in place."""
        quantization.fuse_modules(  # type: ignore[no-untyped-call]
            self,
            [
                ["conv1", "relu1"],
                ["conv2", "relu2"],
                ["conv3", "relu3"],
                ["fc1", "relu4"],
            ],
            inplace=True,
        )


def _select_backend(backend: str) -> None:
    if backend not in torch.backends.quantized.supported_engines or backend == "none":
        raise ValueError(f"unsupported quantization backend: {backend}")
    torch.backends.quantized.engine = backend


def dynamic_quantize(model: CompressionCNN, *, backend: str) -> CompressionCNN:
    """Apply INT8 dynamic quantization to all linear layers."""
    _select_backend(backend)
    quantized = quantization.quantize_dynamic(  # type: ignore[no-untyped-call]
        deepcopy(model).eval(),
        {nn.Linear},
        dtype=torch.qint8,
        inplace=False,
    )
    return cast(CompressionCNN, quantized)


def prepare_static(model: QuantizableCNN, *, backend: str) -> QuantizableCNN:
    """Fuse and attach observers for post-training static quantization."""
    _select_backend(backend)
    prepared = deepcopy(model).eval()
    prepared.fuse_model()
    prepared.qconfig = quantization.get_default_qconfig(  # type: ignore[no-untyped-call]
        backend
    )
    quantization.prepare(prepared, inplace=True)  # type: ignore[no-untyped-call]
    return prepared


def convert_static(prepared: QuantizableCNN) -> QuantizableCNN:
    """Convert a calibrated model to quantized operators."""
    converted = deepcopy(prepared).eval()
    quantization.convert(converted, inplace=True)  # type: ignore[no-untyped-call]
    return converted


def calibrate(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    image_limit: int,
) -> int:
    """Run exactly image_limit representative images through observers."""
    if image_limit <= 0:
        raise ValueError("image_limit must be positive")
    seen = 0
    model.eval()
    with torch.inference_mode():
        for images, _labels in batches:
            remaining = image_limit - seen
            if remaining <= 0:
                break
            selected = images[:remaining]
            model(selected)
            seen += int(selected.shape[0])
    if seen != image_limit:
        raise ValueError(f"calibration data provided {seen} of {image_limit} images")
    return seen
