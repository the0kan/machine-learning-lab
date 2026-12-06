import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from lab07.src.config import load_config as load_lab7_config
from lab07.src.data import DatasetSources, create_dataloaders
from lab07.src.models import StudentCNN, TeacherCNN
from lab07.src.structured import structured_prune_filters
from lab08.src import run_all as workflow
from lab08.src.config import load_config
from lab08.src.run_all import (
    _manual_examples,
    _select_calibration_batches,
    _write_json,
    _write_rows,
)


def test_calibration_selection_is_deterministic_and_exact() -> None:
    images = torch.arange(10 * 28 * 28, dtype=torch.float32).reshape(10, 1, 28, 28)
    labels = torch.arange(10)
    loader = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)

    first = _select_calibration_batches(loader, image_limit=5, seed=42)
    second = _select_calibration_batches(loader, image_limit=5, seed=42)

    assert sum(batch[0].shape[0] for batch in first) == 5
    assert torch.equal(
        torch.cat([batch[1] for batch in first]),
        torch.cat([batch[1] for batch in second]),
    )


def test_csv_writer_uses_git_safe_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv"

    _write_rows(path, [{"name": "baseline", "accuracy": 0.9}])

    assert path.read_text(encoding="utf-8") == "name,accuracy\nbaseline,0.9\n"
    assert b"\r\n" not in path.read_bytes()


def test_json_and_manual_examples_are_machine_readable(tmp_path: Path) -> None:
    weights = torch.tensor([[-1.0, -0.5, 0.5, 1.0]])
    payload = _manual_examples(weights, (8, 4, 2))
    path = tmp_path / "examples.json"

    _write_json(path, payload)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["formula"] == "scale=max(abs(W))/qmax; zero_point=0"
    assert set(saved["bit_widths"]) == {"8", "4", "2"}


def test_tiny_end_to_end_workflow_writes_all_evidence(
    tmp_path: Path, monkeypatch
) -> None:
    lab8_config = replace(
        load_config(Path("lab08/config.yaml")),
        calibration_images=5,
        warmup_runs=0,
        timed_runs=1,
        results_dir=tmp_path / "results",
        artifacts_dir=tmp_path / "artifacts",
        lab7_checkpoint_dir=tmp_path / "checkpoints",
    )
    lab7_config = load_lab7_config(Path("lab07/config.yaml")).with_data_sizes(
        train_size=16,
        validation_size=4,
    )
    generator = torch.Generator().manual_seed(7)
    images = torch.randn(26, 1, 28, 28, generator=generator)
    labels = torch.arange(26) % 10
    loaders = create_dataloaders(
        lab7_config,
        batch_size=4,
        datasets=DatasetSources(
            full_train=TensorDataset(images[:20], labels[:20]),
            test=TensorDataset(images[20:], labels[20:]),
        ),
    )

    lab8_config.lab7_checkpoint_dir.mkdir(parents=True)
    teacher = TeacherCNN()
    pruned = structured_prune_filters(teacher, 0.5)
    student = StudentCNN()
    torch.save(
        {"model_state": teacher.state_dict()},
        lab8_config.lab7_checkpoint_dir / "teacher_baseline.pt",
    )
    torch.save(
        {"model_state": pruned.state_dict()},
        lab8_config.lab7_checkpoint_dir / "structured_0.50.pt",
    )
    torch.save(
        {"model_state": student.state_dict()},
        lab8_config.lab7_checkpoint_dir / "student_distilled.pt",
    )
    monkeypatch.setattr(workflow, "load_config", lambda _path: lab8_config)
    monkeypatch.setattr(workflow, "create_dataloaders", lambda _config: loaders)

    workflow.run_all(tmp_path / "config.yaml")

    comparison = pd.read_csv(lab8_config.results_dir / "variant_comparison.csv")
    validation = json.loads(
        (lab8_config.results_dir / "onnx_validation.json").read_text(encoding="utf-8")
    )
    assert len(comparison) == 7
    assert validation["maximum_absolute_error"] < 1e-4
    assert (lab8_config.results_dir / "accuracy_vs_latency.png").is_file()
    assert (lab8_config.artifacts_dir / "baseline.onnx").is_file()
