from pathlib import Path
from typing import cast

import torch

from lab07.src import run_all as workflow
from lab07.src.config import load_config
from lab07.src.data import LoaderBundle
from lab07.src.models import TeacherCNN
from lab07.src.run_all import _load_state


def test_load_state_ignores_legacy_thop_profile_buffers(tmp_path: Path) -> None:
    source = TeacherCNN()
    state = source.state_dict()
    state["total_ops"] = torch.tensor([0.0])
    state["total_params"] = torch.tensor([0.0])
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"model_state": state}, checkpoint)

    restored = TeacherCNN()
    _load_state(restored, checkpoint, torch.device("cpu"))

    assert torch.equal(restored.conv1.weight, source.conv1.weight)


def test_study_completion_and_resumable_dispatch(tmp_path: Path, monkeypatch) -> None:
    config = load_config(Path("lab07/config.yaml")).with_paths(
        results_dir=tmp_path / "results",
        checkpoint_dir=tmp_path / "checkpoints",
    )
    calls: list[str] = []

    def write_named_result(name: str, rows: int):
        def fake(*_args, **_kwargs) -> None:
            calls.append(name)
            workflow._write_rows(
                config.paths.results_dir / name,
                [{"row": index} for index in range(rows)],
            )

        return fake

    monkeypatch.setattr(
        workflow,
        "run_unstructured_study",
        write_named_result(
            "unstructured_pruning.csv",
            2 * len(config.pruning.unstructured_sparsities),
        ),
    )
    monkeypatch.setattr(
        workflow,
        "run_structured_study",
        write_named_result(
            "structured_pruning.csv", len(config.pruning.structured_amounts)
        ),
    )
    monkeypatch.setattr(
        workflow,
        "run_distillation_study",
        write_named_result("distillation.csv", 2),
    )
    loaders = cast(LoaderBundle, object())

    workflow._run_studies(config, loaders, TeacherCNN())
    assert calls == [
        "unstructured_pruning.csv",
        "structured_pruning.csv",
        "distillation.csv",
    ]
    assert workflow._study_complete(config.paths.results_dir / "distillation.csv", 2)
    assert b"\r\n" not in (config.paths.results_dir / "distillation.csv").read_bytes()

    workflow._run_studies(config, loaders, TeacherCNN())
    assert len(calls) == 3


def test_run_all_dispatches_complete_workflow(tmp_path: Path, monkeypatch) -> None:
    config = load_config(Path("lab07/config.yaml")).with_paths(
        results_dir=tmp_path / "results",
        checkpoint_dir=tmp_path / "checkpoints",
    )
    loaders = cast(LoaderBundle, object())
    teacher = TeacherCNN()
    calls: list[str] = []

    monkeypatch.setattr(workflow, "load_config", lambda _path: config)
    monkeypatch.setattr(workflow, "create_dataloaders", lambda _config: loaders)
    monkeypatch.setattr(
        workflow, "_train_or_load_teacher", lambda _config, _loaders: teacher
    )
    monkeypatch.setattr(
        workflow,
        "_run_studies",
        lambda _config, _loaders, _teacher: calls.append("studies"),
    )
    monkeypatch.setattr(
        workflow,
        "_run_efficiency_table",
        lambda _config, _loaders, _teacher: calls.append("efficiency"),
    )
    monkeypatch.setattr(
        workflow, "generate_plots", lambda _results: calls.append("plots")
    )

    workflow.run_all(tmp_path / "config.yaml")

    assert calls == ["studies", "efficiency", "plots"]
