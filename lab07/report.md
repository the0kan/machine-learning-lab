# Lab 7: Pruning and Knowledge Distillation

## Experimental setup

All experiments use Fashion-MNIST with a deterministic seed of 42, a fixed 55,000/5,000 train-validation split, and the official 10,000-image test set. Images are normalized with the training-set constants used by the repository. Training uses Adam with learning rate 0.001, weight decay 0.0001, and batch size 128 on CPU.

The oversized teacher is a three-convolution CNN with channels 32, 64, and 128, followed by a 144-unit hidden layer. It has 997,434 trainable parameters, which meets the manual's approximately one-million-parameter target. The compact student uses channels 16, 32, and 48 with a 32-unit hidden layer and has 94,298 parameters. The teacher was trained for eight epochs. Every pruned model was fine-tuned for the required three epochs with a fixed mask. Both students were trained for ten epochs.

The best validation checkpoint from each run was evaluated once on the held-out test set. CPU batch-1 latency is the median of 200 timed forward passes after 20 warm-ups. THOP reports multiply-accumulate operations for one image. Dense and sparse sizes are actual serialized PyTorch state files.

## Oversized baseline

| Test accuracy | Parameters | Dense size | MACs | Median CPU latency |
|---:|---:|---:|---:|---:|
| 92.29% | 997,434 | 3.81 MiB | 30,031,776 | 0.498 ms |

The baseline provides the teacher for distillation and the common starting weights for every pruning experiment. Its best validation accuracy was 92.66% at epoch 6. The saved training history includes all eight epochs, including the later epochs in which training accuracy continued to rise while validation accuracy stopped improving.

## Unstructured magnitude pruning

Weights were ranked by absolute value. Global pruning ranks all convolution and linear weights together. Layer-wise pruning ranks each layer independently. The masks remain fixed during fine-tuning: masked gradients are zeroed and the masks are reapplied after every optimizer step.

| Strategy | Sparsity | Test accuracy | Dense size | Sparse COO size | Median latency |
|---|---:|---:|---:|---:|---:|
| Global | 0% | 92.41% | 3.81 MiB | 20.44 MiB | 0.556 ms |
| Global | 25% | 92.61% | 3.81 MiB | 15.66 MiB | 0.539 ms |
| Global | 50% | 92.77% | 3.81 MiB | 10.75 MiB | 0.776 ms |
| Global | 75% | 92.55% | 3.81 MiB | 5.64 MiB | 0.673 ms |
| Global | 90% | **92.93%** | 3.81 MiB | 2.43 MiB | 0.461 ms |
| Global | 95% | 92.70% | 3.81 MiB | 1.29 MiB | 0.926 ms |
| Layer-wise | 0% | 92.57% | 3.81 MiB | 20.44 MiB | 0.748 ms |
| Layer-wise | 25% | 92.34% | 3.81 MiB | 15.33 MiB | 0.629 ms |
| Layer-wise | 50% | 92.69% | 3.81 MiB | 10.22 MiB | 0.648 ms |
| Layer-wise | 75% | 92.66% | 3.81 MiB | 5.11 MiB | 0.524 ms |
| Layer-wise | 90% | 91.61% | 3.81 MiB | 2.05 MiB | 0.957 ms |
| Layer-wise | 95% | 86.50% | 3.81 MiB | 1.03 MiB | 0.672 ms |

![Accuracy versus observed sparsity](results/unstructured_accuracy_vs_sparsity.png)

Global pruning preserved accuracy throughout the tested range and reached 92.93% at 90% sparsity. Layer-wise pruning degraded sharply at 95%, because it forces the same fraction to be removed from every layer, including small or sensitive layers. Sparse COO serialization is inefficient at low sparsity because it stores indices as well as values. It becomes smaller than the dense state only at high sparsity.

Unstructured sparsity did not produce a reliable dense CPU speed-up. The parameter shapes and the reported 30,031,776 MACs stay unchanged, so ordinary dense convolution and matrix-multiplication kernels still execute the same shaped operations. The latency readings also vary with system load and do not decrease monotonically. A specialized sparse kernel and a supported sparse storage layout would be required for a practical runtime gain.

## Structured filter pruning

For each convolution, filters were ranked by L2 norm. The lowest-ranked 10%, 25%, or 50% were physically removed. Downstream convolution inputs and the first fully connected layer were rebuilt to match the retained channels.

| Filters removed | Channels | Test accuracy | Parameters | MACs | Dense size | Median latency |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 32x64x128 | 92.29% | 997,434 | 30,031,776 | 3.81 MiB | 0.498 ms |
| 10% | 29x58x115 | 92.44% | 888,665 | 24,651,576 | 3.39 MiB | 0.565 ms |
| 25% | 24x48x96 | 92.52% | 731,194 | 17,105,184 | 2.79 MiB | 0.573 ms |
| 50% | 16x32x64 | **92.60%** | 476,474 | 7,791,264 | 1.82 MiB | 0.505 ms |

![Accuracy versus physical filter removal](results/structured_accuracy_vs_pruning.png)

At 50% filter removal, the model uses 52.2% fewer parameters and 74.1% fewer MACs than the teacher while test accuracy is 0.31 percentage points higher in this run. The single latency series is noisy, but the separate efficiency measurement recorded 0.235 ms for this model versus 0.545 ms for the teacher. Unlike unstructured masks, physical channel removal reduces the dense operations that the CPU must execute.

## Knowledge distillation

The distilled student uses the required temperature `T=4` and `alpha=0.5`. Its objective is

`alpha * CE(y, student) + (1 - alpha) * T^2 * KL(student_T || teacher_T)`.

The teacher is frozen and evaluated without gradients. The plain and distilled students use the same architecture, initialization seed, data split, optimizer, and ten-epoch budget.

| Student training | Test accuracy | Parameters | MACs | Dense size | Median latency |
|---|---:|---:|---:|---:|---:|
| Plain CE | **91.86%** | 94,298 | 6,510,656 | 0.36 MiB | 0.618 ms |
| Distilled, T=4, alpha=0.5 | 91.58% | 94,298 | 6,510,656 | 0.36 MiB | 0.474 ms |

![Plain student versus distilled student](results/distillation_comparison.png)

Distillation did not improve test accuracy under this fixed configuration: it was 0.28 percentage points below the plain student. This is a valid negative result rather than evidence of an implementation failure. Both students are 90.5% smaller and require 78.3% fewer MACs than the teacher. Since their architectures are identical, the latency difference in this one benchmark should be treated as measurement variation, not as a distillation speed-up.

## Chapter 9 efficiency pillars

| Pillar | Action and evidence | Limitation |
|---|---|---|
| Data | One deterministic split and one preprocessing pipeline are reused for every comparison. | Fashion-MNIST is small and may not predict behavior on larger inputs. |
| Model | Global 90% sparsity retained 92.93% accuracy. Physical 50% filter removal retained 92.60% with 476,474 parameters. The plain student reached 91.86% with 94,298 parameters. | Sparse storage helps only at high sparsity, and distillation did not beat plain training here. |
| Compute | Physical 50% pruning reduced MACs from 30.03M to 7.79M. The student reduced them to 6.51M. | Unstructured masks leave dense MAC counts unchanged without sparse kernels. |
| Energy | For 5,000 batch-1 inferences, elapsed-time estimates using an explicit 15 W CPU assumption were 1.229e-5 kWh for the teacher, 7.146e-6 kWh for structured 50%, and 7.793e-6 kWh for the plain student. | These are comparative estimates, not readings from a hardware power meter. macOS `powermetrics` was not used because it requires administrator access. |

The best accuracy-only result was global pruning at 90% sparsity. The most useful dense deployment trade-off was structured 50% pruning because it kept accuracy while reducing actual tensor dimensions and MACs. The plain student is the smallest and lowest-compute option, with a 0.43 percentage-point accuracy loss relative to the teacher. No single method is best for every deployment constraint.

## Reproduction

Run the complete resumable workflow from the repository root:

```bash
python -m lab07.src.run_all
```

The command regenerates the CSV files and plots under `lab07/results/`. Local checkpoints and serialized model copies are excluded from Git because they are large generated artifacts. All numerical claims in this report come from the committed CSV evidence.
