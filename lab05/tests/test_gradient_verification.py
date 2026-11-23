from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from lab05.src.verify_gradients import run_gradient_check, save_gradient_check


def test_gradient_check_matches_pytorch_and_central_difference() -> None:
    result = run_gradient_check(a=1.2, b=-0.7, c=2.0, epsilon=1e-6)

    assert result["expression"] == "((a*b + c)**2).relu().sum()"
    assert result["max_abs_difference"] < 1e-6
    assert set(result["custom_gradients"]) == {"a", "b", "c"}
    assert set(result["pytorch_gradients"]) == {"a", "b", "c"}
    assert set(result["numerical_gradients"]) == {"a", "b", "c"}


def test_gradient_check_can_be_saved_as_json(tmp_path: Path) -> None:
    output_path = tmp_path / "gradient_check.json"

    result = save_gradient_check(output_path)

    assert output_path.is_file()
    assert result["threshold"] == 1e-6
    assert result["passed"] is True


def test_gradient_script_runs_directly_from_repository_root() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    script = repository_root / "lab05" / "src" / "verify_gradients.py"

    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=repository_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
