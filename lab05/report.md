# Lab 5: Frameworks and Automatic Differentiation

## Objective

This lab implements a scalar reverse-mode automatic differentiation engine and compares it with PyTorch. The work covers dynamic computation-graph construction, topological backpropagation, gradient accumulation, numerical verification, training overhead, traced execution, and tensor memory layout.

## Scalar autograd engine

The `Value` node stores scalar data, a scalar gradient, its ordered parent nodes, the local derivative for each parent, the operation that created it, and a local backward closure. Addition, multiplication, powers, ReLU, exponential, logarithm, and sigmoid operations create new nodes during the forward pass. Reflected scalar addition and multiplication are also supported.

`backward()` first creates a topological ordering with a depth-first traversal. It clears stale gradients, sets the output gradient to `1.0`, and visits nodes in reverse topological order. Every local rule uses `+=`, so a node used by several graph paths receives the sum of all gradient contributions instead of having an earlier contribution overwritten.

## Gradient verification

The required expression was evaluated as:

```text
((a*b + c)**2).relu().sum()
```

The inputs were `a=1.2`, `b=-0.7`, and `c=2.0`. Numerical gradients used a central difference with `epsilon=1e-6`.

| Variable | Custom engine | PyTorch autograd | Numerical gradient | Largest custom difference |
|---|---:|---:|---:|---:|
| `a` | -1.624000 | -1.624000 | -1.6239999997 | 2.997e-10 |
| `b` | 2.784000 | 2.784000 | 2.7840000001 | 8.894e-11 |
| `c` | 2.320000 | 2.320000 | 2.3200000002 | 2.221e-10 |

The maximum absolute difference was `2.9969e-10`, which is below the required `1e-6` threshold. The custom gradients matched PyTorch exactly for all three variables.

## Tiny `make_moons` model

Both implementations trained the same `2 -> 8 -> 1` network with a ReLU hidden layer, sigmoid output, and binary cross-entropy loss. The experiment used 80 standardized samples, 40 full-batch SGD epochs, learning rate `0.1`, fixed seeds, and five timed runs. Timing covers the training loop and excludes dataset creation and model construction.

| Engine | Median training time | Median final loss | Median final accuracy |
|---|---:|---:|---:|
| Custom scalar autograd | 1.351031 s | 0.440169 | 86.25% |
| PyTorch | 0.003927 s | 0.440169 | 86.25% |

PyTorch was `344.06x` faster while reaching the same median loss and accuracy. The difference comes from vectorized tensor kernels and an optimized autograd implementation. The custom engine creates and visits many Python scalar objects on every epoch, which is useful for learning but inefficient for model training.

## PyTorch graph inspection

The inspected model used `Linear(16, 32) -> ReLU -> Linear(32, 8)`. The scalar mean loss produced a graph rooted at `MeanBackward0`. Ten graph nodes were found, including `AddmmBackward0`, `ReluBackward0`, `TBackward0`, and `AccumulateGrad`. These nodes show how PyTorch records tensor operations during eager execution and connects parameter leaves to the final loss.

## Eager versus traced execution

The model was evaluated on a CPU input with shape `[128, 16]` and dtype `torch.float32`. Both eager and `torch.jit.trace` modes received 20 warm-up calls. The reported values are medians of 25 repeats with 100 forward calls per repeat.

| Execution mode | Median time per forward |
|---|---:|
| Eager | 11.117 microseconds |
| `torch.jit.trace` | 7.496 microseconds |

Tracing was `1.48x` faster for this stable model and input shape. Compilation or tracing helps when the same computation graph is executed repeatedly, so the one-time graph capture or compilation cost can be amortized. It may not help short one-off jobs, very small workloads dominated by dispatch overhead, or models whose data-dependent control flow and changing shapes do not fit a fixed trace.

## Contiguous versus non-contiguous tensors

A tensor was transposed to create a non-contiguous `[512, 256]` view. The contiguous copy had stride `[256, 1]`, while the view had stride `[1, 512]`; both used `torch.float32`. The benchmark reshaped each tensor to one dimension after 20 warm-up calls, using the same 25 by 100 timing procedure.

| Layout | Contiguous | Median `reshape(-1)` time |
|---|---:|---:|
| Contiguous copy | Yes | 0.326 microseconds |
| Transposed view | No | 37.643 microseconds |

The non-contiguous reshape was `115.53x` slower because flattening that view requires a memory copy, while reshaping the contiguous tensor can return a cheap view. The result is operation-specific: some PyTorch kernels handle strided layouts directly, while operations that require contiguous storage pay an additional conversion cost.

## Reproducibility and evidence

Run the complete workflow from the repository root after activating the project environment:

```bash
python lab05/src/run_all.py
```

The command regenerates:

- `results/gradient_check.json`
- `results/moons_training_runs.csv`
- `results/moons_summary.json`
- `results/framework_benchmark.json`
- `results/run_summary.json`

The JSON files retain the raw timing repeats, tensor metadata, graph nodes, gradient values, and summary ratios. Timing values are local CPU measurements and should not be treated as hardware-independent performance claims.
