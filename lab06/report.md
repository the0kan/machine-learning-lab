# Lab 06: Reproducible Training Pipeline and Performance Studies

**Student:** Okan Ozkan<br>
**Student ID:** 79841

## 1. Reproducible baseline

The Lab 3 CNN was reused without changing its architecture. It contains 20,490 trainable parameters and is trained on Fashion-MNIST with a fixed seed of 42. The YAML configuration controls the dataset split, optimizer, scheduler, batch size, worker count, experiment grids, output paths, and profiler schedule. Every training run logs its parameters, per-epoch metrics, summary, and checkpoints to the local MLflow store.

The default configuration uses Adam, cosine annealing, batch size 128, and five epochs. It reached **89.68% validation accuracy** and **89.38% test accuracy**. The complete workflow produced 22 finished MLflow runs.

## 2. One-epoch profile

One full training epoch was executed under `torch.profiler`. To keep trace processing practical on CPU, the profiler used one wait step, two warm-up steps, and a representative ten-step active window inside that epoch. The percentages below therefore describe the active sample, not a wall-clock decomposition of every batch in the epoch.

| Category | CPU time (ms) | Share |
|---|---:|---:|
| Data loading | 53.903 | 19.30% |
| Forward pass | 56.302 | 20.16% |
| Backward pass | 165.721 | 59.33% |
| Optimizer step | 3.384 | 1.21% |

Backward propagation is the main compute bottleneck in the sampled steps. Data loading is material but is not dominant. The full Chrome trace is saved as `results/profiler_trace.json`.

## 3. DataLoader worker study

All worker settings used the same seed, model, batch size, and one-epoch budget.

| Workers | Throughput (samples/s) | Epoch time (s) | Test accuracy |
|---:|---:|---:|---:|
| 0 | **4741.82** | **11.90** | 83.89% |
| 1 | 4173.47 | 15.35 | 83.89% |
| 2 | 3847.05 | 16.78 | 83.89% |
| 4 | 3063.60 | 20.69 | 83.89% |
| 8 | 2218.34 | 28.48 | 83.89% |

`num_workers=0` was fastest on this macOS CPU environment. Extra worker processes added startup and inter-process overhead for the small, locally cached Fashion-MNIST samples. This is an environment-specific result rather than a general rule for every dataset or machine.

## 4. Batch-size trade-off

Each batch size was trained for the same five-epoch budget.

| Batch size | Throughput (samples/s) | Peak RSS (MB) | Validation accuracy | Test accuracy |
|---:|---:|---:|---:|---:|
| 32 | 3700.79 | 638.78 | **90.92%** | **90.72%** |
| 64 | 4157.38 | 700.03 | 90.38% | 89.97% |
| 128 | 4528.38 | 766.05 | 89.68% | 89.38% |
| 256 | 4788.51 | 875.97 | 88.54% | 88.20% |
| 512 | **5210.16** | 747.62 | 87.02% | 86.88% |

Larger batches increased throughput, but accuracy decreased across this fixed five-epoch budget. Batch 32 is the best choice when accuracy is the priority; batch 512 is the fastest. Peak RSS is process-level memory on CPU, so allocator and operating-system behavior can make it non-monotonic.

## 5. Optimizer and scheduler comparison

All six combinations received exactly ten epochs. The table reports the last epoch and the test accuracy of the best validation checkpoint.

| Optimizer | Scheduler | Final validation accuracy | Final validation loss | Test accuracy |
|---|---|---:|---:|---:|
| SGD + momentum | StepLR | 86.22% | 0.3977 | 86.19% |
| SGD + momentum | CosineAnnealingLR | 86.18% | 0.3942 | 86.23% |
| SGD + momentum | ReduceLROnPlateau | 86.46% | 0.3788 | 86.21% |
| Adam | StepLR | 90.66% | 0.2630 | 90.19% |
| Adam | CosineAnnealingLR | **90.66%** | 0.2599 | **90.21%** |
| Adam | ReduceLROnPlateau | 90.22% | **0.2588** | 89.89% |

Adam converged much faster than SGD at the configured learning rate. Adam with cosine annealing gave the highest test accuracy, although the difference from Adam with StepLR was only 0.02 percentage points.

## 6. Gradient accumulation

Physical batch 256 was compared with physical batch 64 and four accumulation steps. Both settings therefore used an effective batch size of 256 and took 215 optimizer steps per epoch.

| Mode | Physical batch | Accumulation | Final validation loss | Final validation accuracy | Test accuracy |
|---|---:|---:|---:|---:|---:|
| Physical batch | 256 | 1 | 0.330399 | 88.54% | 88.20% |
| Gradient accumulation | 64 | 4 | 0.330468 | 88.56% | 88.21% |

The final validation-loss difference was only 0.000069 and the accuracy difference was 0.02 percentage points. The nearly overlapping curves confirm that accumulation reproduced the large-batch optimization behavior while using a smaller physical batch.

## 7. Checkpoint interruption and resume

A reference run trained continuously for six epochs. A second run stopped after epoch 3, saved model, optimizer, scheduler, epoch, and random-number-generator states, and resumed at epoch 4.

The resumed history contains epochs 1 through 6 with no duplicated epoch. Its final test accuracy was **89.49%**, compared with **89.38%** for the uninterrupted reference. The maximum validation-loss difference was 0.01374 and fell to 0.00130 by epoch 6. The small temporary difference at the boundary is consistent with DataLoader sampling state not being serialized, while the final curves and accuracy remain closely aligned.

## 8. Conclusions and evidence

The experiments show three practical trade-offs. First, the fastest DataLoader setting must be measured on the actual platform; more workers were slower here. Second, larger batches improved throughput but reduced accuracy under an equal epoch budget. Third, gradient accumulation matched a physical large batch closely, making it useful when memory limits prevent the desired batch size.

The main graded evidence is stored in:

- `results/profiler_breakdown.csv`, `profiler_breakdown.png`, and `profiler_trace.json`;
- `results/worker_study.csv` and `worker_throughput.png`;
- `results/batch_size_study.csv` and `batch_tradeoffs.png`;
- `results/optimizer_scheduler_study.csv` and `optimizer_scheduler.png`;
- `results/accumulation_summary.csv`, `accumulation_history.csv`, and `accumulation_comparison.png`;
- `results/resume_summary.json`, `resume_comparison.csv`, and `resume_comparison.png`;
- `mlruns/` for the 22 recorded MLflow runs and `checkpoints/` for saved checkpoints;
- `project_proposal.md` and `OzkanOkan_79841_MachineLearning_IndividualProjectProposal.pdf` for the individual project proposal.

Measurements were collected on macOS arm64 with Python 3.11.8, PyTorch 2.3.1, and CPU execution.
