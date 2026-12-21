# Machine Learning Systems Laboratory

Coursework repository for a machine learning systems laboratory. The work focuses not only on model accuracy, but also on reproducibility, benchmarking, resource usage, and deployment constraints.

The repository will contain 11 laboratory assignments and a final project. Each lab keeps its implementation, generated evidence, and report together.

[Open HearSafe](https://the0kan.github.io/machine-learning-lab/) · [Individual project report](project/report/HearSafe_Final_Report.md) · [Lab 10 evidence](lab10/report.md)

## Progress

| Work | Status | Focus |
|---|---|---|
| [Lab 01](lab01/) | Complete | Reproducible environment, baseline models, system measurements, and deployment fit |
| [Lab 02](lab02/) | Complete | NumPy neural network, gradient checking, hyperparameter comparison, and timing |
| [Lab 03](lab03/) | Complete | MLP, CNN, and attention accuracy, FLOPs, parameter, and latency trade-offs |
| [Lab 04](lab04/) | Complete | Leakage-free Adult data pipeline, validation, feature engineering, quality audit, and data card |
| [Lab 05](lab05/) | Complete | Scalar autograd, gradient validation, framework execution, and tensor-layout benchmarks |
| [Lab 06](lab06/) | Complete | Reproducible training, profiling, throughput studies, gradient accumulation, and checkpoint resume |
| [Lab 07](lab07/) | Complete | Unstructured and structured pruning, storage and latency analysis, and knowledge distillation |
| [Lab 08](lab08/) | Complete | Quantization, ONNX export and individual project baseline |
| [Lab 09](lab09/) | Complete | Controlled latency, throughput, CPU scaling, roofline, energy, and runtime benchmarks |
| [Lab 10](lab10/report.md) | Complete | FastAPI, Docker, regression tests, CI, load testing and drift monitoring |
| Lab 11 | Planned | Awaiting lab instructions |
| [HearSafe](project/) | [Live demo](https://the0kan.github.io/machine-learning-lab/) | On-device audio classification across 50 categories |

## Lab 01 at a glance

Lab 01 uses the scikit-learn Breast Cancer Wisconsin dataset and a reproducible 70/30 stratified split (`random_state=42`). It compares:

- Logistic Regression with feature standardization
- Random Forest with 100 estimators

### Results

Measurements were collected on the local development machine. Training time is the median of five runs after one warm-up. Single-sample inference time is the median of 100 runs after one warm-up.

| Model | Test accuracy | Median training | Median inference | Saved model size |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9883 | 1.507 ms | 0.042 ms | 2.232 KB |
| Random Forest | 0.9357 | 58.816 ms | 0.779 ms | 284.087 KB |

Under the assignment's stated limits, both measured configurations fit the Cloud, Edge, and Mobile budgets. Neither fits the TinyML memory budget. See the [complete Lab 01 report](lab01/report.md) for the methodology, memory measurements, limitations, and deployment reasoning.

## Repository structure

```text
machine-learning-lab/
├── README.md
├── requirements.txt
├── data/                 # Local datasets; excluded from Git
├── lab01/
│   ├── report.md
│   ├── src/
│   └── results/
├── lab02/ ... lab11/
│   ├── report.md
│   ├── src/
│   └── results/
└── project/
    ├── README.md
    ├── src/
    ├── results/
    ├── data_card.md
    └── model_card.md
```

## Reproduce Lab 01

### Requirements

- Python 3.11.8
- Git
- macOS, Linux, or Windows

Create and activate an isolated environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

On Windows, activate it with:

```powershell
.venv\Scripts\activate
```

Install the exact top-level versions required by the lab manual:

```bash
python -m pip install --upgrade pip
python -m pip install --use-deprecated=legacy-resolver -r requirements.txt
python -m pip install packaging==24.2 protobuf==4.25.9 pytz==2024.2
```

Run the Lab 01 workflow:

```bash
python lab01/src/print_versions.py > lab01/results/versions.txt
python lab01/src/train_baselines.py
python lab01/src/benchmark_models.py
```

Generated evidence is stored in [`lab01/results/`](lab01/results/):

- `versions.txt` - Python and package versions
- `baseline_accuracy.csv` - test accuracy for both models
- `system_measurements.csv` - timing, model size, and peak process memory
- `logistic_regression.joblib` and `random_forest.joblib` - fitted models

## Reproduce Lab 02

Open [`lab02/Machine_Learning_Lab2.ipynb`](lab02/Machine_Learning_Lab2.ipynb) with the repository's Python 3.11.8 environment and run all cells from top to bottom. The notebook performs the dataset split, forward and backward propagation checks, numerical gradient check, six training runs, accuracy comparison, and timing measurements.

Refresh the environment evidence with:

```bash
python lab02/src/print_versions.py > lab02/results/versions.txt
```

Generated evidence is stored in [`lab02/results/`](lab02/results/):

- `versions.txt` - Python and package versions
- `loss_curves.png` - per-epoch cross-entropy loss for all six configurations
- `timing_breakdown.txt` - median forward and backward times
- `timing_breakdown.png` - visual comparison of the timing measurements

See the [complete Lab 02 report](lab02/report.md) for the methodology, accuracy table, gradient-check evidence, timing interpretation, and conclusions.

## Reproduce Lab 03

Fashion-MNIST is downloaded automatically to the ignored repository-level `data/` directory. Run the workflow with the pinned Python 3.11.8 environment:

```bash
python lab03/src/print_versions.py > lab03/results/versions.txt
python lab03/src/data_loader.py
python lab03/src/models.py
python lab03/src/cost_analysis.py
python lab03/src/benchmark_latency.py
python lab03/src/train_models.py
python lab03/src/plot_tradeoffs.py
```

The workflow implements and trains the three required architectures, compares hand-calculated FLOPs with THOP, measures batch-1 and batch-128 CPU latency, and generates the graded trade-off plots. See the [complete Lab 03 report](lab03/report.md) for the measured results and architecture analysis.

## Reproduce Lab 04

Run the complete Adult data-quality workflow from the repository root:

```bash
python lab04/src/run_pipeline.py --config lab04/config.yaml
```

The command downloads UCI Adult through OpenML, validates the raw schema, creates the split before cleaning, fits all preprocessing on training data only, compares Logistic Regression with and without two derived features, audits duplicate-label conflicts, saves the fitted transformer, computes a processed-data SHA256, and regenerates the data card. See the [complete Lab 04 report](lab04/report.md) and [data card](lab04/data_card.md).

## Reproduce Lab 05

Run the complete automatic-differentiation and framework workflow from the repository root:

```bash
python lab05/src/run_all.py
```

The command verifies the scalar autograd engine against PyTorch and numerical gradients, runs the five-training comparison on `make_moons`, inspects a PyTorch autograd graph, benchmarks eager versus traced execution, and measures contiguous versus non-contiguous tensor behavior. See the [complete Lab 05 report](lab05/report.md).

## Reproduce Lab 06

Run the complete YAML-driven Fashion-MNIST workflow from the repository root:

```bash
python lab06/src/run_all.py
```

The resumable command trains the Lab 3 CNN baseline, records a one-epoch profile, evaluates the required worker and batch-size grids, compares six optimizer/scheduler combinations, verifies gradient accumulation, tests checkpoint resume, logs 22 MLflow runs, and regenerates all evidence plots. See the [complete Lab 06 report](lab06/report.md), [individual project proposal](lab06/project_proposal.md), and [one-page proposal PDF](lab06/OzkanOkan_79841_MachineLearning_IndividualProjectProposal.pdf).

## Reproduce Lab 07

Run the complete YAML-driven compression workflow from the repository root:

```bash
python -m lab07.src.run_all
```

The resumable command trains the approximately one-million-parameter Fashion-MNIST teacher, evaluates global and layer-wise fixed magnitude masks at six sparsity levels, physically removes low-L2 convolution filters at three levels, compares a plain compact student with a distilled student, and regenerates the graded CSV and plot evidence. Checkpoints and serialized model copies are local reproducibility artifacts and are excluded from Git. See the [complete Lab 07 report](lab07/report.md).

## Reproduce Lab 08

Lab 8 reuses the locally generated Lab 7 checkpoints. Run the quantization and export workflow from the repository root:

```bash
python -m lab08.src.run_all
```

The command performs manual tensor quantization analysis at 8, 4, and 2 bits, calibrates static INT8 models on 500 deterministic training images, benchmarks the seven required variants, exports the float baseline to ONNX, validates numerical agreement, and regenerates the two deployment trade-off plots. See the [Lab 08 report](lab08/report.md). The separate HearSafe project baseline is documented in the [project report](project/report/HearSafe_Final_Report.md).

## Reproduce Lab 09

Review the written [benchmark protocol](lab09/protocol.md), connect the laptop to AC power, and run:

```bash
python -m lab09.src.run_all
```

The command reuses the Lab 8 FP32 Fashion-MNIST CNN and ONNX graph, records latency percentiles and cold-start behavior, measures batch throughput and CPU thread scaling, runs the roofline-style workloads, estimates training and inference energy with CodeCarbon, compares PyTorch with ONNX Runtime, and regenerates all evidence plots. See the [complete Lab 09 report](lab09/report.md).

## Reproducibility rules

- Random seeds are fixed at 42 for Python, NumPy, and PyTorch.
- The train/test split is stratified and fixed with `random_state=42`.
- Timing results use a warm-up followed by repeated measurements.
- Reports contain results and explanations; executable code stays under `src/`.
- Every completed lab is committed separately so that the Git history documents the work.

## Known dependency conflict

The required package list pins both `mlflow==2.14.1` and `pyarrow==16.1.0`, while MLflow 2.14.1 declares `pyarrow<16`. The repository retains the exact top-level versions specified by the lab manual. Lab 01 does not import MLflow or PyArrow, so this conflict does not affect its experiments. It is also documented in the Lab 01 report.

## Documentation

- [Lab 01 report](lab01/report.md)
- [Lab 02 report](lab02/report.md)
- [Lab 03 report](lab03/report.md)
- [Lab 04 report](lab04/report.md)
- [Lab 04 data card](lab04/data_card.md)
- [Lab 05 report](lab05/report.md)
- [Lab 06 report](lab06/report.md)
- [Lab 06 project proposal](lab06/project_proposal.md)
- [Lab 06 one-page proposal PDF](lab06/OzkanOkan_79841_MachineLearning_IndividualProjectProposal.pdf)
- [Lab 07 report](lab07/report.md)
- [Lab 08 report](lab08/report.md)
- [Lab 09 report](lab09/report.md)
- [Lab 09 benchmark protocol](lab09/protocol.md)
- [Pinned dependencies](requirements.txt)

## Author

Okan Ozkan
