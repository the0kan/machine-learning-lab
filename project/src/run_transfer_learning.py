"""Evaluate frozen ImageNet features on log-Mel spectrograms for fold one."""

from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import accuracy_score, f1_score  # type: ignore[import-untyped]
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import (  # type: ignore[import-untyped]
    MobileNet_V3_Small_Weights,
    mobilenet_v3_small,
)

from project.src.config import load_config
from project.src.data import audit_subset, load_subset_records
from project.src.run_cnn import load_or_create_features
from project.src.training import seed_everything


class FrozenMobileNetFeatures(nn.Module):
    """Use a pretrained visual backbone as a spectrogram feature extractor."""

    def __init__(self) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features.eval()
        self.pool = nn.AdaptiveAvgPool2d(1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, spectrograms: torch.Tensor) -> torch.Tensor:
        minimum = spectrograms.amin(dim=(2, 3), keepdim=True)
        maximum = spectrograms.amax(dim=(2, 3), keepdim=True)
        images = (spectrograms - minimum) / (maximum - minimum).clamp_min(1e-6)
        images = images.repeat(1, 3, 1, 1)
        images = functional.interpolate(
            images, size=(128, 128), mode="bilinear", align_corners=False
        )
        images = (images - self.mean) / self.std
        return self.pool(self.features(images)).flatten(1)


def _extract(features: np.ndarray, model: nn.Module) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(features).float()),
        batch_size=64,
        shuffle=False,
        num_workers=0,
    )
    rows: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for (batch,) in loader:
            rows.append(model(batch).cpu().numpy())
    return np.concatenate(rows).astype(np.float32)


def run() -> dict[str, float | int | str]:
    config = load_config()
    seed_everything(config.seed + 800)
    records = load_subset_records(config.paths.metadata_csv, config.classes)
    audit_subset(records, config.classes)
    spectrograms = load_or_create_features(records, config)
    targets = np.asarray([record.target for record in records], dtype=np.int64)
    folds = np.asarray([record.fold for record in records], dtype=np.int64)
    validation_fold = 1
    train_mask = folds != validation_fold
    validation_mask = folds == validation_fold

    extractor = FrozenMobileNetFeatures()
    embeddings = _extract(spectrograms, extractor)
    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=1500,
        random_state=config.seed,
        n_jobs=1,
    )
    classifier.fit(embeddings[train_mask], targets[train_mask])
    predictions = classifier.predict(embeddings[validation_mask])
    summary: dict[str, float | int | str] = {
        "validation_fold": validation_fold,
        "backbone": "MobileNetV3-Small ImageNet-1K",
        "backbone_trainable": 0,
        "backbone_parameters": sum(
            parameter.numel() for parameter in extractor.parameters()
        ),
        "embedding_dimension": int(embeddings.shape[1]),
        "classifier_trainable_parameters": int(
            classifier.coef_.size + classifier.intercept_.size
        ),
        "accuracy": float(accuracy_score(targets[validation_mask], predictions)),
        "macro_f1": float(
            f1_score(
                targets[validation_mask],
                predictions,
                labels=np.arange(len(config.classes)),
                average="macro",
                zero_division=0,
            )
        ),
        "protocol": "frozen pretrained backbone with balanced linear classifier",
    }
    output = config.paths.results_dir / "transfer_learning_summary.json"
    output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[transfer] fold={validation_fold}, macro-F1={summary['macro_f1']:.4f}, "
        f"accuracy={summary['accuracy']:.4f}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run()
