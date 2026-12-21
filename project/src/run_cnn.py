"""Train and evaluate the compact HearSafe CNN over five official folds."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns  # type: ignore[import-untyped]
import torch
from sklearn.metrics import confusion_matrix, recall_score  # type: ignore[import-untyped]
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from project.src.config import HearSafeConfig, load_config
from project.src.data import (
    ClipRecord,
    audit_subset,
    load_subset_records,
    load_waveform,
)
from project.src.features import LogMelExtractor
from project.src.models import (
    CompactSoundCNN,
    estimated_fp32_size_bytes,
    parameter_count,
)
from project.src.training import (
    CachedSpectrogramDataset,
    evaluate,
    fit,
    seed_everything,
)


def _cache_path() -> Path:
    return Path("project/cache/logmel_spectrograms.npz")


def load_or_create_features(
    records: list[ClipRecord], config: HearSafeConfig
) -> np.ndarray:
    """Cache full spectrograms locally; never commit the cache."""
    path = _cache_path()
    filenames = np.asarray([record.filename for record in records])
    if path.is_file():
        cached = np.load(path)
        if np.array_equal(cached["filenames"], filenames):
            return np.asarray(cached["features"], dtype=np.float32)

    extractor = LogMelExtractor(config.audio).eval()
    rows = []
    for record in records:
        waveform = load_waveform(config.paths.audio_dir / record.filename, config.audio)
        rows.append(extractor(waveform).detach().cpu().numpy())
    features = np.stack(rows).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, features=features, filenames=filenames)
    return features


def _model(config: HearSafeConfig) -> CompactSoundCNN:
    return CompactSoundCNN(
        channels=config.model.channels,
        hidden_features=config.model.hidden_features,
        dropout=config.model.dropout,
        classes=len(config.classes),
    )


def balanced_sampler(targets: np.ndarray, seed: int) -> WeightedRandomSampler:
    """Sample classes uniformly even when a source class has extra recordings."""
    counts = np.bincount(targets)
    weights = [float(1.0 / counts[target]) for target in targets]
    return WeightedRandomSampler(
        weights,
        num_samples=len(targets),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


def run(config_path: Path = Path("project/config.yaml")) -> None:
    config = load_config(config_path)
    seed_everything(config.seed)
    records = load_subset_records(config.paths.metadata_csv, config.classes)
    audit_subset(records, config.classes)
    features = load_or_create_features(records, config)
    targets = np.asarray([record.target for record in records])
    fold_values = np.asarray([record.fold for record in records])
    device = torch.device("cpu")
    config.paths.results_dir.mkdir(parents=True, exist_ok=True)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)

    fold_rows: list[dict[str, float | int]] = []
    history_rows: list[dict[str, float | int]] = []
    all_targets: list[int] = []
    all_predictions: list[int] = []
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    for fold in config.training.folds:
        train_mask = fold_values != fold
        validation_mask = fold_values == fold
        train_dataset = CachedSpectrogramDataset(
            features[train_mask],
            targets[train_mask],
            training=True,
            seed=config.seed + fold,
        )
        validation_dataset = CachedSpectrogramDataset(
            features[validation_mask],
            targets[validation_mask],
            training=False,
            seed=config.seed,
        )
        training_loader = DataLoader(
            train_dataset,
            batch_size=config.training.batch_size,
            sampler=balanced_sampler(targets[train_mask], config.seed + fold),
            num_workers=0,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=0,
        )
        model = _model(config)
        checkpoint = config.paths.artifacts_dir / f"cnn_fold_{fold}.pt"
        result = fit(
            model,
            training_loader,
            validation_loader,
            epochs=config.training.epochs,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            patience=config.training.early_stopping_patience,
            checkpoint_path=checkpoint,
            device=device,
            classes=len(config.classes),
        )
        _, accuracy, macro_f1, fold_targets, predictions = evaluate(
            model, validation_loader, criterion, device, len(config.classes)
        )
        fold_rows.append(
            {
                "validation_fold": fold,
                "best_epoch": result.best_epoch,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
            }
        )
        for row in result.history:
            history_rows.append({"fold": fold, **asdict(row)})
        all_targets.extend(fold_targets.tolist())
        all_predictions.extend(predictions.tolist())
        print(
            f"[cnn] fold {fold}: macro-F1={macro_f1:.4f}, "
            f"accuracy={accuracy:.4f}, epoch={result.best_epoch}",
            flush=True,
        )

    with (config.paths.results_dir / "cnn_folds.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0]))
        writer.writeheader()
        writer.writerows(fold_rows)
    with (config.paths.results_dir / "cnn_training_history.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history_rows[0]))
        writer.writeheader()
        writer.writerows(history_rows)

    target_array = np.asarray(all_targets)
    prediction_array = np.asarray(all_predictions)
    labels = np.arange(len(config.classes))
    confusion = confusion_matrix(target_array, prediction_array, labels=labels)
    recall = recall_score(
        target_array,
        prediction_array,
        labels=labels,
        average=None,
        zero_division=0,
    )
    np.savetxt(
        config.paths.results_dir / "cnn_confusion_matrix.csv",
        confusion,
        fmt="%d",
        delimiter=",",
        header=",".join(config.classes),
        comments="",
    )
    with (config.paths.results_dir / "cnn_per_class_recall.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        recall_writer = csv.writer(handle)
        recall_writer.writerow(["category", "recall"])
        recall_writer.writerows(zip(config.classes, recall, strict=True))

    model = _model(config)
    summary = {
        "accuracy_mean": float(np.mean([row["accuracy"] for row in fold_rows])),
        "accuracy_population_std": float(
            np.std([row["accuracy"] for row in fold_rows])
        ),
        "macro_f1_mean": float(np.mean([row["macro_f1"] for row in fold_rows])),
        "macro_f1_population_std": float(
            np.std([row["macro_f1"] for row in fold_rows])
        ),
        "parameter_count": parameter_count(model),
        "estimated_fp32_tensor_bytes": estimated_fp32_size_bytes(model),
    }
    (config.paths.results_dir / "cnn_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    figure, axis = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=config.classes,
        yticklabels=config.classes,
        ax=axis,
    )
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Five-fold Compact CNN")
    figure.tight_layout()
    figure.savefig(config.paths.results_dir / "cnn_confusion_matrix.png", dpi=160)
    plt.close(figure)
    print(f"[cnn] mean macro-F1={summary['macro_f1_mean']:.4f}")


if __name__ == "__main__":
    run()
