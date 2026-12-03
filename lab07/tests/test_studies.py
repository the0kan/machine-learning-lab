from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from lab07.src.config import load_config
from lab07.src.data import DatasetSources, create_dataloaders
from lab07.src.models import TeacherCNN
from lab07.src.studies import (
    run_distillation_study,
    run_structured_study,
    run_unstructured_study,
)


def _tiny_setup(tmp_path: Path):
    config = load_config(Path("lab07/config.yaml")).with_paths(
        data_dir=tmp_path / "data",
        results_dir=tmp_path / "results",
        checkpoint_dir=tmp_path / "checkpoints",
    )
    config = config.with_data_sizes(train_size=16, validation_size=4)
    config = replace(
        config,
        training=replace(
            config.training,
            baseline_epochs=1,
            finetune_epochs=1,
            student_epochs=1,
            batch_size=4,
        ),
        benchmark=replace(config.benchmark, warmup_runs=0, timed_runs=1),
    )
    generator = torch.Generator().manual_seed(7)
    images = torch.randn(26, 1, 28, 28, generator=generator)
    labels = torch.arange(26) % 10
    loaders = create_dataloaders(
        config,
        datasets=DatasetSources(
            full_train=TensorDataset(images[:20], labels[:20]),
            test=TensorDataset(images[20:], labels[20:]),
        ),
    )
    return config, loaders


def test_unstructured_study_records_both_mask_strategies(tmp_path: Path) -> None:
    config, loaders = _tiny_setup(tmp_path)

    rows = run_unstructured_study(
        TeacherCNN(),
        loaders,
        config,
        sparsities=(0.5,),
    )

    assert {row["strategy"] for row in rows} == {"global", "layerwise"}
    assert all(abs(float(row["observed_sparsity"]) - 0.5) < 1e-5 for row in rows)
    assert all(float(row["latency_ms"]) > 0.0 for row in rows)
    assert (config.paths.results_dir / "unstructured_pruning.csv").is_file()


def test_structured_study_records_physical_reduction(tmp_path: Path) -> None:
    config, loaders = _tiny_setup(tmp_path)

    rows = run_structured_study(
        TeacherCNN(),
        loaders,
        config,
        amounts=(0.5,),
    )

    assert len(rows) == 1
    assert rows[0]["parameters"] == 476_474
    assert int(rows[0]["macs"]) > 0
    assert float(rows[0]["latency_ms"]) > 0.0
    assert (config.paths.results_dir / "structured_pruning.csv").is_file()


def test_distillation_study_compares_plain_and_distilled_students(
    tmp_path: Path,
) -> None:
    config, loaders = _tiny_setup(tmp_path)

    rows = run_distillation_study(TeacherCNN(), loaders, config)

    assert {row["training"] for row in rows} == {"plain", "distilled"}
    assert all(row["parameters"] == 94_298 for row in rows)
    assert all(float(row["latency_ms"]) > 0.0 for row in rows)
    assert (config.paths.results_dir / "distillation.csv").is_file()
