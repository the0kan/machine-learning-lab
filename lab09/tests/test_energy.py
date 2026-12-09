from pathlib import Path

import pytest

from lab09.src.energy import read_codecarbon_result


def test_read_codecarbon_result_extracts_energy_and_emissions(tmp_path: Path) -> None:
    path = tmp_path / "emissions.csv"
    path.write_text(
        "project_name,run_id,duration,emissions,energy_consumed,cpu_energy\n"
        "lab09-training,generated-run-id,12.5,0.000002,0.00050,0.00040\n",
        encoding="utf-8",
    )

    result = read_codecarbon_result(path, experiment_id="train")

    assert result.workload == "lab09-training"
    assert result.duration_seconds == pytest.approx(12.5)
    assert result.energy_kwh == pytest.approx(0.00050)
    assert result.emissions_kg_co2eq == pytest.approx(0.000002)


def test_read_codecarbon_result_rejects_missing_experiment(tmp_path: Path) -> None:
    path = tmp_path / "emissions.csv"
    path.write_text(
        "project_name,experiment_id,duration,emissions,energy_consumed,cpu_energy\n"
        "lab09-training,train,1,0,0,0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not found"):
        read_codecarbon_result(path, experiment_id="inference")
