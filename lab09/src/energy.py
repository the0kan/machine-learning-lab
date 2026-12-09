"""CodeCarbon integration and evidence parsing."""

from __future__ import annotations

import csv
import platform
import warnings
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from codecarbon import OfflineEmissionsTracker  # type: ignore[import-untyped]


@dataclass(frozen=True)
class EnergyResult:
    """Energy and carbon estimates emitted by CodeCarbon."""

    workload: str
    experiment_id: str
    duration_seconds: float
    energy_kwh: float
    cpu_energy_kwh: float
    emissions_kg_co2eq: float


def read_codecarbon_result(path: Path, *, experiment_id: str) -> EnergyResult:
    """Read the most recent CodeCarbon row for one experiment."""
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    has_experiment_column = bool(rows and "experiment_id" in rows[0])
    matches = (
        [row for row in rows if row.get("experiment_id") == experiment_id]
        if has_experiment_column
        else rows[-1:]
    )
    if not matches:
        raise ValueError(f"CodeCarbon experiment not found: {experiment_id}")
    row = matches[-1]
    return EnergyResult(
        workload=row["project_name"],
        experiment_id=row.get("experiment_id", experiment_id),
        duration_seconds=float(row["duration"]),
        energy_kwh=float(row["energy_consumed"]),
        cpu_energy_kwh=float(row["cpu_energy"]),
        emissions_kg_co2eq=float(row["emissions"]),
    )


def track_energy(
    workload: Callable[[], None],
    *,
    project_name: str,
    experiment_id: str,
    output_dir: Path,
    country_iso_code: str = "POL",
    default_cpu_power_watts: int = 30,
) -> EnergyResult:
    """Run one workload under CodeCarbon's offline estimation model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = f"codecarbon_{experiment_id}.csv"
    with ExitStack() as stack:
        if platform.system() == "Darwin":
            # CodeCarbon 2.4.2 probes sudo powermetrics before checking whether
            # a constant-power estimate was requested. Skip that privileged
            # probe and use the explicit power assumption on macOS.
            stack.enter_context(
                patch(
                    "codecarbon.core.powermetrics.is_powermetrics_available",
                    return_value=False,
                )
            )
        tracker = OfflineEmissionsTracker(
            country_iso_code=country_iso_code,
            project_name=project_name,
            experiment_id=experiment_id,
            output_dir=str(output_dir),
            output_file=output_file,
            measure_power_secs=1,
            default_cpu_power=default_cpu_power_watts,
            log_level="error",
            save_to_file=True,
        )
    tracker.start()
    try:
        workload()
    finally:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The behavior of DataFrame concatenation.*",
                category=FutureWarning,
            )
            tracker.stop()
    return read_codecarbon_result(output_dir / output_file, experiment_id=experiment_id)
