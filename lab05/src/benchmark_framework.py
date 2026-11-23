"""Measure PyTorch execution modes, autograd graph nodes, and tensor layout cost."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, cast

import torch
from torch import nn


class SmallModel(nn.Module):
    """A small feed-forward model used for graph and execution inspection."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.network(features))


def _autograd_graph() -> dict[str, Any]:
    torch.manual_seed(42)
    model = SmallModel()
    features = torch.randn(4, 16, requires_grad=True)
    loss = model(features).mean()
    root = loss.grad_fn
    if root is None:
        raise RuntimeError("Expected an autograd graph for the differentiable loss")

    nodes: list[str] = []
    edges: list[dict[str, str]] = []
    visited: set[int] = set()

    def visit(function: Any) -> None:
        identifier = id(function)
        if identifier in visited:
            return
        visited.add(identifier)
        parent_name = type(function).__name__
        nodes.append(parent_name)
        for next_function, _ in function.next_functions:
            if next_function is None:
                continue
            child_name = type(next_function).__name__
            edges.append({"from": parent_name, "to": child_name})
            visit(next_function)

    visit(root)
    return {
        "root": type(root).__name__,
        "node_count": len(nodes),
        "nodes": nodes,
        "edges": edges,
    }


def _time_calls(
    operation: Callable[[], torch.Tensor],
    *,
    warmup: int,
    repeats: int,
    iterations_per_repeat: int,
) -> list[float]:
    with torch.inference_mode():
        for _ in range(warmup):
            operation()
        timings: list[float] = []
        for _ in range(repeats):
            start = perf_counter()
            for _ in range(iterations_per_repeat):
                operation()
            elapsed = perf_counter() - start
            timings.append(elapsed / iterations_per_repeat)
    return timings


def _execution_benchmark(
    *,
    warmup: int,
    repeats: int,
    iterations_per_repeat: int,
) -> dict[str, Any]:
    torch.manual_seed(42)
    model = SmallModel().eval()
    features = torch.randn(128, 16)
    traced = torch.jit.trace(model, features)  # type: ignore[no-untyped-call]
    traced = torch.jit.freeze(traced.eval())

    eager_times = _time_calls(
        lambda: model(features),
        warmup=warmup,
        repeats=repeats,
        iterations_per_repeat=iterations_per_repeat,
    )
    traced_times = _time_calls(
        lambda: traced(features),
        warmup=warmup,
        repeats=repeats,
        iterations_per_repeat=iterations_per_repeat,
    )
    eager_median = median(eager_times)
    traced_median = median(traced_times)
    return {
        "comparison": "eager_vs_torch_jit_trace",
        "warmup_calls": warmup,
        "repeats": repeats,
        "iterations_per_repeat": iterations_per_repeat,
        "input_shape": list(features.shape),
        "input_dtype": str(features.dtype),
        "eager": {
            "raw_seconds_per_call": eager_times,
            "median_seconds_per_call": eager_median,
        },
        "traced": {
            "raw_seconds_per_call": traced_times,
            "median_seconds_per_call": traced_median,
        },
        "traced_speedup_over_eager": eager_median / traced_median,
    }


def _layout_benchmark(
    *,
    warmup: int,
    repeats: int,
    iterations_per_repeat: int,
) -> dict[str, Any]:
    torch.manual_seed(42)
    base = torch.randn(256, 512)
    non_contiguous = base.transpose(0, 1)
    contiguous = non_contiguous.contiguous()

    contiguous_times = _time_calls(
        lambda: contiguous.reshape(-1),
        warmup=warmup,
        repeats=repeats,
        iterations_per_repeat=iterations_per_repeat,
    )
    non_contiguous_times = _time_calls(
        lambda: non_contiguous.reshape(-1),
        warmup=warmup,
        repeats=repeats,
        iterations_per_repeat=iterations_per_repeat,
    )
    contiguous_median = median(contiguous_times)
    non_contiguous_median = median(non_contiguous_times)

    def metadata(tensor: torch.Tensor, timings: list[float]) -> dict[str, Any]:
        return {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "stride": list(tensor.stride()),
            "is_contiguous": tensor.is_contiguous(),
            "raw_seconds_per_call": timings,
            "median_seconds_per_call": median(timings),
        }

    return {
        "operation": "tensor.reshape(-1)",
        "warmup_calls": warmup,
        "repeats": repeats,
        "iterations_per_repeat": iterations_per_repeat,
        "contiguous": metadata(contiguous, contiguous_times),
        "non_contiguous": metadata(non_contiguous, non_contiguous_times),
        "non_contiguous_to_contiguous_time_ratio": (
            non_contiguous_median / contiguous_median
        ),
    }


def run_framework_benchmark(
    output_path: Path,
    *,
    warmup: int = 20,
    repeats: int = 25,
    iterations_per_repeat: int = 100,
) -> dict[str, Any]:
    """Run all required framework experiments and save JSON evidence."""
    result = {
        "pytorch_version": torch.__version__,
        "device": "cpu",
        "autograd_graph": _autograd_graph(),
        "execution": _execution_benchmark(
            warmup=warmup,
            repeats=repeats,
            iterations_per_repeat=iterations_per_repeat,
        ),
        "tensor_layout": _layout_benchmark(
            warmup=warmup,
            repeats=repeats,
            iterations_per_repeat=iterations_per_repeat,
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    """Generate the graded framework benchmark artifact."""
    output_path = (
        Path(__file__).resolve().parents[1] / "results" / "framework_benchmark.json"
    )
    result = run_framework_benchmark(output_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
