"""Storage, compute, and CPU-latency measurement helpers."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Protocol, cast

import torch
from thop import profile  # type: ignore[import-untyped]
from torch import nn


class EnergyMeasurement(Protocol):
    """Minimum CodeCarbon measurement used by this module."""

    energy_consumed: float


class EnergyTracker(Protocol):
    """Minimum tracker interface, injectable for deterministic tests."""

    final_emissions_data: EnergyMeasurement | None

    def start(self) -> None: ...

    def stop(self) -> float | None: ...


def save_dense_state(model: nn.Module, path: Path) -> int:
    """Serialize the ordinary dense state dict and return its byte size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path.stat().st_size


def save_sparse_state(model: nn.Module, path: Path) -> int:
    """Serialize matrix and convolution weights as sparse COO tensors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sparse_state: dict[str, torch.Tensor] = {}
    for name, value in model.state_dict().items():
        tensor = cast(torch.Tensor, value.detach().cpu())
        if name.endswith("weight") and tensor.ndim >= 2:
            sparse_state[name] = tensor.to_sparse_coo().coalesce()  # type: ignore[no-untyped-call]
        else:
            sparse_state[name] = tensor
    torch.save(sparse_state, path)
    return path.stat().st_size


def benchmark_latency_ms(
    model: nn.Module,
    sample: torch.Tensor,
    *,
    warmup_runs: int,
    timed_runs: int,
) -> float:
    """Measure median batch-one forward latency in milliseconds."""
    if warmup_runs < 0 or timed_runs <= 0:
        raise ValueError("benchmark repetitions must be valid")
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup_runs):
            model(sample)
        timings: list[float] = []
        for _ in range(timed_runs):
            started = perf_counter()
            model(sample)
            timings.append((perf_counter() - started) * 1000.0)
    return median(timings)


def profile_macs(model: nn.Module, sample: torch.Tensor) -> int:
    """Return THOP multiply-accumulate operations for one forward pass."""
    profiled_model = deepcopy(model).eval()
    macs, _ = profile(profiled_model, inputs=(sample,), verbose=False)
    return int(macs)


def benchmark_energy_kwh(
    model: nn.Module,
    sample: torch.Tensor,
    *,
    iterations: int,
    tracker_factory: Callable[[], EnergyTracker],
) -> float:
    """Measure total inference energy with CodeCarbon in kilowatt-hours."""
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    model.eval()
    tracker = tracker_factory()
    tracker.start()
    with torch.inference_mode():
        for _ in range(iterations):
            model(sample)
    tracker.stop()
    measurement = tracker.final_emissions_data
    if measurement is None:
        raise RuntimeError("CodeCarbon did not return an energy measurement")
    return float(measurement.energy_consumed)


def estimate_energy_kwh(
    model: nn.Module,
    sample: torch.Tensor,
    *,
    iterations: int,
    assumed_power_watts: float,
    clock: Callable[[], float] = perf_counter,
) -> float:
    """Estimate inference energy from elapsed time and an explicit power assumption."""
    if iterations <= 0 or assumed_power_watts <= 0.0:
        raise ValueError("iterations and assumed power must be positive")
    model.eval()
    started = clock()
    with torch.inference_mode():
        for _ in range(iterations):
            model(sample)
    elapsed_seconds = clock() - started
    return elapsed_seconds * assumed_power_watts / 3_600_000.0
