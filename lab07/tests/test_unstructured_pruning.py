from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lab07.src.pruning import (
    FixedMasker,
    global_magnitude_masks,
    layerwise_magnitude_masks,
    model_sparsity,
)
from lab07.src.training import fit


def _weighted_model() -> nn.Sequential:
    model = nn.Sequential(
        nn.Linear(4, 2, bias=False),
        nn.ReLU(),
        nn.Linear(2, 1, bias=False),
    )
    with torch.no_grad():
        model[0].weight.copy_(torch.arange(1, 9, dtype=torch.float32).reshape(2, 4))
        model[2].weight.copy_(torch.tensor([[9.0, 10.0]]))
    return model


def test_global_masks_remove_smallest_weights_across_layers() -> None:
    model = _weighted_model()

    masks = global_magnitude_masks(model, 0.3)
    FixedMasker(masks).apply(model)

    assert masks["0.weight"].flatten().tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    assert masks["2.weight"].flatten().tolist() == [1, 1]
    assert model_sparsity(model) == pytest.approx(0.3)


def test_layerwise_masks_remove_smallest_weights_in_each_layer() -> None:
    model = _weighted_model()

    masks = layerwise_magnitude_masks(model, 0.5)
    FixedMasker(masks).apply(model)

    assert masks["0.weight"].flatten().tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert masks["2.weight"].flatten().tolist() == [0, 1]
    assert model_sparsity(model) == pytest.approx(0.5)


def test_fixed_mask_survives_finetuning(tmp_path: Path) -> None:
    torch.manual_seed(4)
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    mask = torch.ones_like(model[1].weight)
    mask[0, 0] = 0
    masker = FixedMasker({"1.weight": mask})
    masker.apply(model)
    loader = DataLoader(
        TensorDataset(torch.rand(8, 1, 2, 2), torch.arange(8) % 2),
        batch_size=4,
    )

    fit(
        model,
        train_loader=loader,
        validation_loader=loader,
        epochs=2,
        learning_rate=0.1,
        device=torch.device("cpu"),
        checkpoint_path=tmp_path / "masked.pt",
        masker=masker,
    )

    assert model[1].weight[0, 0].item() == 0.0
