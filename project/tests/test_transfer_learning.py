from __future__ import annotations

import torch

from project.src.run_transfer_learning import FrozenMobileNetFeatures


def test_frozen_transfer_backbone_returns_embeddings(monkeypatch) -> None:
    monkeypatch.setattr(
        "project.src.run_transfer_learning.mobilenet_v3_small",
        lambda weights: _TinyBackbone(),
    )
    model = FrozenMobileNetFeatures()
    output = model(torch.randn(2, 1, 64, 216))
    assert output.shape == (2, 4)
    assert not any(parameter.requires_grad for parameter in model.parameters())


class _TinyBackbone:
    def __init__(self) -> None:
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 4, kernel_size=3, padding=1),
            torch.nn.ReLU(),
        )
