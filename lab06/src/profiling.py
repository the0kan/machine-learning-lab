"""PyTorch profiler evidence for one complete training epoch."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol, cast

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from lab06.src.config import LabConfig
from lab06.src.data import LoaderBundle, create_dataloaders, seed_everything
from lab06.src.model import CNNClassifier
from lab06.src.training import build_optimizer


class ProfilerEvent(Protocol):
    """Minimal event interface shared by PyTorch and test fixtures."""

    key: str
    cpu_time_total: float


RANGE_NAMES = {
    "data_loading": "lab06.data_loading",
    "forward": "lab06.forward",
    "backward": "lab06.backward",
    "optimizer_step": "lab06.optimizer_step",
}


def _range_totals(events: Iterable[ProfilerEvent]) -> dict[str, float]:
    totals = {category: 0.0 for category in RANGE_NAMES}
    reverse_names = {
        event_name: category for category, event_name in RANGE_NAMES.items()
    }
    for event in events:
        category = reverse_names.get(event.key)
        if category is not None:
            totals[category] += max(0.0, float(event.cpu_time_total))
    return totals


def summarize_profile(events: Iterable[ProfilerEvent]) -> dict[str, float]:
    """Convert required named CPU ranges into normalized percentage shares."""
    totals = _range_totals(events)
    overall = sum(totals.values())
    if overall == 0.0:
        return {category: 0.0 for category in RANGE_NAMES}
    return {category: value / overall * 100.0 for category, value in totals.items()}


def profile_one_epoch(
    config: LabConfig,
    output_directory: Path,
    *,
    loaders: LoaderBundle | None = None,
) -> dict[str, float]:
    """Profile data, forward, backward, and optimizer time for one epoch."""
    seed_everything(config.seed)
    bundle = loaders if loaders is not None else create_dataloaders(config)
    device = torch.device(config.device)
    model = CNNClassifier().to(device)
    optimizer = build_optimizer(model, config)
    criterion = nn.CrossEntropyLoss()
    model.train()
    output_directory.mkdir(parents=True, exist_ok=True)
    captured_events: list[ProfilerEvent] = []
    captured_table = ""

    def save_trace(profiler: Any) -> None:
        nonlocal captured_events, captured_table
        averages = profiler.key_averages()
        captured_events = list(cast(Iterable[ProfilerEvent], averages))
        captured_table = averages.table(sort_by="cpu_time_total", row_limit=50)
        profiler.export_chrome_trace(str(output_directory / "profiler_trace.json"))

    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        schedule=schedule(
            wait=config.profiler.wait_steps,
            warmup=config.profiler.warmup_steps,
            active=config.profiler.active_steps,
            repeat=1,
        ),
        on_trace_ready=save_trace,
    ) as profiler:
        iterator = iter(bundle.train)
        while True:
            with record_function(RANGE_NAMES["data_loading"]):
                try:
                    features, labels = next(iterator)
                except StopIteration:
                    break
            features = cast(torch.Tensor, features).to(device)
            labels = cast(torch.Tensor, labels).to(device)
            optimizer.zero_grad(set_to_none=True)
            with record_function(RANGE_NAMES["forward"]):
                logits = model(features)
                loss = cast(torch.Tensor, criterion(logits, labels))
            with record_function(RANGE_NAMES["backward"]):
                loss.backward()  # type: ignore[no-untyped-call]
            with record_function(RANGE_NAMES["optimizer_step"]):
                optimizer.step()
            profiler.step()

    if not captured_events:
        raise RuntimeError("Profiler schedule captured no active training steps")
    totals_microseconds = _range_totals(captured_events)
    shares = summarize_profile(captured_events)
    rows: list[dict[str, Any]] = [
        {
            "category": category,
            "cpu_time_ms": totals_microseconds[category] / 1000.0,
            "share_percent": shares[category],
        }
        for category in RANGE_NAMES
    ]

    csv_path = output_directory / "profiler_breakdown.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["category", "cpu_time_ms", "share_percent"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    (output_directory / "profiler_breakdown.json").write_text(
        json.dumps(
            {
                "device": str(device),
                "epoch_batches": len(bundle.train),
                "shares_percent": shares,
                "cpu_time_ms": {
                    category: value / 1000.0
                    for category, value in totals_microseconds.items()
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    clean_table = "\n".join(line.rstrip() for line in captured_table.splitlines())
    (output_directory / "profiler_table.txt").write_text(
        clean_table + "\n",
        encoding="utf-8",
    )
    return shares
