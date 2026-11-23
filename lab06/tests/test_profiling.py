from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from lab06.src.config import load_config
from lab06.src.data import DatasetSources, create_dataloaders
from lab06.src.profiling import profile_one_epoch, summarize_profile


@dataclass(frozen=True)
class FakeEvent:
    key: str
    cpu_time_total: float


def test_summarize_profile_normalizes_required_named_ranges() -> None:
    events = [
        FakeEvent("lab06.data_loading", 10.0),
        FakeEvent("lab06.forward", 20.0),
        FakeEvent("lab06.backward", 30.0),
        FakeEvent("lab06.optimizer_step", 40.0),
    ]

    shares = summarize_profile(events)

    assert shares == {
        "data_loading": pytest.approx(10.0),
        "forward": pytest.approx(20.0),
        "backward": pytest.approx(30.0),
        "optimizer_step": pytest.approx(40.0),
    }
    assert sum(shares.values()) == pytest.approx(100.0)


def test_summarize_profile_handles_missing_ranges_without_negative_shares() -> None:
    shares = summarize_profile([FakeEvent("lab06.forward", 5.0)])

    assert shares["forward"] == pytest.approx(100.0)
    assert shares["data_loading"] == 0.0
    assert shares["backward"] == 0.0
    assert shares["optimizer_step"] == 0.0
    assert all(value >= 0.0 for value in shares.values())


def test_profile_one_epoch_saves_summary_trace_and_table(tmp_path: Path) -> None:
    base = load_config(Path("lab06/config.yaml"))
    config = replace(
        base,
        paths=replace(base.paths, results_dir=tmp_path),
        training=replace(base.training, batch_size=4, num_workers=0),
        data=replace(base.data, train_size=8, validation_size=4),
        profiler=replace(base.profiler, wait_steps=0, warmup_steps=1, active_steps=1),
    )
    images = torch.randn(12, 1, 28, 28)
    labels = torch.arange(12) % 10
    sources = DatasetSources(
        full_train=TensorDataset(images, labels),
        test=TensorDataset(images[:4], labels[:4]),
    )
    loaders = create_dataloaders(config, datasets=sources)

    shares = profile_one_epoch(config, tmp_path, loaders=loaders)

    assert set(shares) == {
        "data_loading",
        "forward",
        "backward",
        "optimizer_step",
    }
    assert sum(shares.values()) == pytest.approx(100.0)
    assert (tmp_path / "profiler_breakdown.csv").is_file()
    assert (tmp_path / "profiler_breakdown.json").is_file()
    assert (tmp_path / "profiler_trace.json").is_file()
    assert (tmp_path / "profiler_table.txt").is_file()
    table_lines = (tmp_path / "profiler_table.txt").read_text().splitlines()
    assert all(line == line.rstrip() for line in table_lines)
    payload = json.loads((tmp_path / "profiler_breakdown.json").read_text())
    assert payload["shares_percent"] == pytest.approx(shares)
