"""Validate the custom scalar autograd engine against independent references."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from lab05.src.value import Value


def _scalar_expression(a: float, b: float, c: float) -> float:
    value = (a * b + c) ** 2
    return max(0.0, value)


def _numerical_gradients(
    a: float,
    b: float,
    c: float,
    epsilon: float,
) -> dict[str, float]:
    values = {"a": a, "b": b, "c": c}
    gradients: dict[str, float] = {}
    for name in values:
        plus = values.copy()
        minus = values.copy()
        plus[name] += epsilon
        minus[name] -= epsilon
        gradients[name] = (_scalar_expression(**plus) - _scalar_expression(**minus)) / (
            2.0 * epsilon
        )
    return gradients


def run_gradient_check(
    a: float,
    b: float,
    c: float,
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """Compare custom gradients with PyTorch autograd and finite differences."""
    custom_values = {
        "a": Value(a, label="a"),
        "b": Value(b, label="b"),
        "c": Value(c, label="c"),
    }
    custom_output = (
        (custom_values["a"] * custom_values["b"] + custom_values["c"]) ** 2
    ).relu()
    custom_output.backward()
    custom_gradients = {name: value.grad for name, value in custom_values.items()}

    torch_values = {
        "a": torch.tensor(a, dtype=torch.float64, requires_grad=True),
        "b": torch.tensor(b, dtype=torch.float64, requires_grad=True),
        "c": torch.tensor(c, dtype=torch.float64, requires_grad=True),
    }
    torch_output = (
        ((torch_values["a"] * torch_values["b"] + torch_values["c"]) ** 2).relu().sum()
    )
    torch_output.backward()
    pytorch_gradients: dict[str, float] = {}
    for name, value in torch_values.items():
        if value.grad is None:
            raise RuntimeError(f"PyTorch did not produce a gradient for {name}")
        pytorch_gradients[name] = float(value.grad.item())
    numerical_gradients = _numerical_gradients(a, b, c, epsilon)

    custom_vs_pytorch = {
        name: abs(custom_gradients[name] - pytorch_gradients[name])
        for name in custom_gradients
    }
    custom_vs_numerical = {
        name: abs(custom_gradients[name] - numerical_gradients[name])
        for name in custom_gradients
    }
    max_abs_difference = max(
        [*custom_vs_pytorch.values(), *custom_vs_numerical.values()]
    )

    return {
        "expression": "((a*b + c)**2).relu().sum()",
        "inputs": {"a": a, "b": b, "c": c},
        "epsilon": epsilon,
        "custom_output": custom_output.data,
        "pytorch_output": float(torch_output.item()),
        "custom_gradients": custom_gradients,
        "pytorch_gradients": pytorch_gradients,
        "numerical_gradients": numerical_gradients,
        "custom_vs_pytorch_abs_difference": custom_vs_pytorch,
        "custom_vs_numerical_abs_difference": custom_vs_numerical,
        "max_abs_difference": max_abs_difference,
    }


def save_gradient_check(output_path: Path) -> dict[str, Any]:
    """Run the required check and save complete JSON evidence."""
    threshold = 1e-6
    result = run_gradient_check(a=1.2, b=-0.7, c=2.0, epsilon=1e-6)
    result["threshold"] = threshold
    result["passed"] = result["max_abs_difference"] < threshold
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    """Generate the graded gradient-check artifact."""
    output_path = (
        Path(__file__).resolve().parents[1] / "results" / "gradient_check.json"
    )
    result = save_gradient_check(output_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
