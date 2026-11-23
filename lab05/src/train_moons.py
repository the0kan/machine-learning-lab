"""Train identical 2-8-1 classifiers with the custom engine and PyTorch."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.datasets import make_moons  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
from torch import nn

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from lab05.src.value import Value

ARCHITECTURE = "2 -> 8 -> 1"
FloatArray = NDArray[np.float64]


def prepare_moons(n_samples: int = 80, seed: int = 42) -> tuple[FloatArray, FloatArray]:
    """Create and standardize a deterministic binary make_moons dataset."""
    features, targets = make_moons(
        n_samples=n_samples,
        noise=0.2,
        random_state=seed,
    )
    scaled = StandardScaler().fit_transform(features).astype(np.float64)
    return scaled, targets.astype(np.float64)


def _initial_arrays(seed: int) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    rng = np.random.default_rng(seed)
    weights_1 = rng.normal(0.0, 0.5, size=(2, 8))
    biases_1 = np.zeros(8, dtype=np.float64)
    weights_2 = rng.normal(0.0, 0.5, size=8)
    bias_2 = 0.0
    return weights_1, biases_1, weights_2, bias_2


def _custom_parameters(
    seed: int,
) -> tuple[list[list[Value]], list[Value], list[Value], Value]:
    weights_1, biases_1, weights_2, bias_2 = _initial_arrays(seed)
    first_layer = [
        [Value(weights_1[row, column]) for column in range(8)] for row in range(2)
    ]
    hidden_biases = [Value(value) for value in biases_1]
    output_weights = [Value(value) for value in weights_2]
    output_bias = Value(bias_2)
    return first_layer, hidden_biases, output_weights, output_bias


def _custom_forward(
    sample: FloatArray,
    parameters: tuple[list[list[Value]], list[Value], list[Value], Value],
) -> Value:
    weights_1, biases_1, weights_2, bias_2 = parameters
    hidden = [
        (
            sample[0] * weights_1[0][unit]
            + sample[1] * weights_1[1][unit]
            + biases_1[unit]
        ).relu()
        for unit in range(8)
    ]
    logit = sum(
        (hidden[unit] * weights_2[unit] for unit in range(8)),
        bias_2,
    )
    return logit.sigmoid()


def _custom_loss(
    features: FloatArray,
    targets: FloatArray,
    parameters: tuple[list[list[Value]], list[Value], list[Value], Value],
) -> tuple[Value, float]:
    probabilities = [_custom_forward(sample, parameters) for sample in features]
    losses = [
        -1.0
        * (
            target * probability.log()
            + (1.0 - target) * (1.0 + (-1.0 * probability)).log()
        )
        for probability, target in zip(probabilities, targets, strict=True)
    ]
    loss = sum(losses, Value(0.0)) * (1.0 / len(losses))
    accuracy = float(
        np.mean(
            [
                (probability.data >= 0.5) == bool(target)
                for probability, target in zip(probabilities, targets, strict=True)
            ]
        )
    )
    return loss, accuracy


def _flatten_custom_parameters(
    parameters: tuple[list[list[Value]], list[Value], list[Value], Value],
) -> list[Value]:
    weights_1, biases_1, weights_2, bias_2 = parameters
    return [
        *(value for row in weights_1 for value in row),
        *biases_1,
        *weights_2,
        bias_2,
    ]


def train_custom_engine(
    features: FloatArray,
    targets: FloatArray,
    *,
    epochs: int,
    learning_rate: float,
    seed: int,
) -> dict[str, Any]:
    """Train the required network with scalar graph reconstruction each epoch."""
    parameters = _custom_parameters(seed)
    trainable = _flatten_custom_parameters(parameters)
    initial_loss, _ = _custom_loss(features, targets, parameters)

    start = perf_counter()
    for _ in range(epochs):
        loss, _ = _custom_loss(features, targets, parameters)
        loss.backward()
        for parameter in trainable:
            parameter.data -= learning_rate * parameter.grad
    training_seconds = perf_counter() - start

    final_loss, final_accuracy = _custom_loss(features, targets, parameters)
    return {
        "engine": "custom_scalar_autograd",
        "architecture": ARCHITECTURE,
        "hidden_activation": "relu",
        "output_activation": "sigmoid",
        "loss": "binary_cross_entropy",
        "epochs": epochs,
        "learning_rate": learning_rate,
        "initial_loss": initial_loss.data,
        "final_loss": final_loss.data,
        "final_accuracy": final_accuracy,
        "training_seconds": training_seconds,
    }


class _TorchMoonModel(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 8, dtype=torch.float64),
            nn.ReLU(),
            nn.Linear(8, 1, dtype=torch.float64),
            nn.Sigmoid(),
        )
        weights_1, biases_1, weights_2, bias_2 = _initial_arrays(seed)
        with torch.no_grad():
            self.network[0].weight.copy_(torch.from_numpy(weights_1.T))
            self.network[0].bias.copy_(torch.from_numpy(biases_1))
            self.network[2].weight.copy_(torch.from_numpy(weights_2.reshape(1, 8)))
            self.network[2].bias.fill_(bias_2)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.network(features))


def train_pytorch(
    features: FloatArray,
    targets: FloatArray,
    *,
    epochs: int,
    learning_rate: float,
    seed: int,
) -> dict[str, Any]:
    """Train the same network using PyTorch eager autograd."""
    torch.manual_seed(seed)
    model = _TorchMoonModel(seed)
    tensor_features = torch.from_numpy(features)
    tensor_targets = torch.from_numpy(targets).reshape(-1, 1)
    loss_function = nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    with torch.no_grad():
        initial_loss = float(
            loss_function(model(tensor_features), tensor_targets).item()
        )

    start = perf_counter()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        probabilities = model(tensor_features)
        loss = loss_function(probabilities, tensor_targets)
        loss.backward()
        optimizer.step()
    training_seconds = perf_counter() - start

    with torch.no_grad():
        probabilities = model(tensor_features)
        final_loss = float(loss_function(probabilities, tensor_targets).item())
        final_accuracy = float(
            ((probabilities >= 0.5) == tensor_targets.bool()).double().mean().item()
        )
    return {
        "engine": "pytorch",
        "architecture": ARCHITECTURE,
        "hidden_activation": "relu",
        "output_activation": "sigmoid",
        "loss": "binary_cross_entropy",
        "epochs": epochs,
        "learning_rate": learning_rate,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "final_accuracy": final_accuracy,
        "training_seconds": training_seconds,
    }


def run_training_benchmark(
    output_directory: Path,
    *,
    runs: int = 5,
    n_samples: int = 80,
    epochs: int = 40,
    learning_rate: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Run both engines five times and save raw and median evidence."""
    features, targets = prepare_moons(n_samples=n_samples, seed=seed)
    records: list[dict[str, Any]] = []
    for run_index in range(runs):
        run_seed = seed + run_index
        records.append(
            {
                "run": run_index + 1,
                **train_custom_engine(
                    features,
                    targets,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    seed=run_seed,
                ),
            }
        )
        records.append(
            {
                "run": run_index + 1,
                **train_pytorch(
                    features,
                    targets,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    seed=run_seed,
                ),
            }
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    runs_path = output_directory / "moons_training_runs.csv"
    with runs_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(records[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)

    summaries: dict[str, dict[str, float]] = {}
    for engine in ("custom_scalar_autograd", "pytorch"):
        engine_records = [record for record in records if record["engine"] == engine]
        summaries[engine] = {
            "median_training_seconds": median(
                float(record["training_seconds"]) for record in engine_records
            ),
            "median_final_loss": median(
                float(record["final_loss"]) for record in engine_records
            ),
            "median_final_accuracy": median(
                float(record["final_accuracy"]) for record in engine_records
            ),
        }
    summary: dict[str, Any] = {
        "dataset": "make_moons",
        "n_samples": n_samples,
        "runs": runs,
        "timing_statistic": "median",
        "architecture": ARCHITECTURE,
        "hidden_activation": "relu",
        "output_activation": "sigmoid",
        "loss": "binary_cross_entropy",
        "epochs": epochs,
        "learning_rate": learning_rate,
        "seed": seed,
        "engines": summaries,
        "pytorch_speedup_over_custom": (
            summaries["custom_scalar_autograd"]["median_training_seconds"]
            / summaries["pytorch"]["median_training_seconds"]
        ),
    }
    (output_directory / "moons_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    """Generate the required five-run training comparison."""
    output_directory = Path(__file__).resolve().parents[1] / "results"
    summary = run_training_benchmark(output_directory)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
