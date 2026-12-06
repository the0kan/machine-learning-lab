# Lab 8: Quantization and Export

## Experimental setup

The workflow reuses the trained Fashion-MNIST models from Lab 7. The baseline is the 997,434-parameter teacher, the pruned model is the physical 50% filter-pruned CNN, and the distilled model is the 94,298-parameter student. All accuracy results use the official 10,000-image test set. CPU latency is the median of 200 batch-one forward passes after 20 warm-ups.

The machine is Apple Silicon (`arm64`), so both dynamic and static quantization use the required `qnnpack` backend. Static post-training quantization uses a deterministic random sample of 500 normalized training images for calibration. These images come from the same training distribution as deployment inputs, but they never come from the validation or test sets.

## Manual symmetric quantization

The selected tensor is `teacher.fc1.weight`, with shape 144 x 6,272. Symmetric signed quantization uses zero-point 0 and

`scale = max(abs(W)) / (2^(bits-1) - 1)`.

The integer value is `round(W / scale)` clipped to the signed symmetric range. Reconstruction multiplies the integer value by the same scale. The full numeric evidence and sample values are saved in `manual_quantization.csv` and `manual_quantization_examples.json`.

| Bits | Scaling | Integer range | MSE | Maximum absolute error |
|---:|---|---:|---:|---:|
| 8 | Per-tensor | -127 to 127 | 2.027e-7 | 0.001021 |
| 8 | Per-channel | -127 to 127 | 8.219e-8 | 0.001021 |
| 4 | Per-tensor | -7 to 7 | 6.138e-5 | 0.018524 |
| 4 | Per-channel | -7 to 7 | 2.639e-5 | 0.018524 |
| 2 | Per-tensor | -1 to 1 | 4.852e-4 | 0.129670 |
| 2 | Per-channel | -1 to 1 | 4.389e-4 | 0.129166 |

Reconstruction error rises sharply as the bit width falls because fewer integer levels are available. Per-channel scaling reduces MSE at every bit width because each output channel receives a scale fitted to its own weight range. Its extra scale metadata is the trade-off.

The handwritten calculation evidence is included below.

![Handwritten symmetric quantization calculation](results/handwritten_quantization.jpg)

## Dynamic and static quantization

Dynamic INT8 quantization converts the baseline model's linear layers. Activations are quantized at runtime, while convolution layers remain float. Static INT8 quantization fuses convolution-ReLU and linear-ReLU pairs, observes weights and activations during calibration, then converts supported operations to quantized kernels.

| Variant | Accuracy | Median latency | Serialized size |
|---|---:|---:|---:|
| Baseline FP32 | 92.29% | 0.348 ms | 3.808 MiB |
| Dynamic INT8 | 92.32% | 0.816 ms | 1.222 MiB |
| Static INT8 | 92.33% | 1.350 ms | 0.959 MiB |

Dynamic quantization reduces baseline storage by 67.9%. Static quantization reduces it by 74.8%. The accuracy differences of 0.03 and 0.04 percentage points are too small to treat as meaningful improvements. On this Apple Silicon CPU, both INT8 versions are slower than the small FP32 network. Quantization and dequantization overhead, operator dispatch, and the already short FP32 workload outweigh the reduced arithmetic cost. The results show why model size and latency must both be measured instead of assuming INT8 is faster.

`qnnpack` also emits a PyTorch warning that dynamic quantization currently ignores `reduce_range`. The backend and library version are recorded in `run_metadata.json` so this behavior is reproducible.

## ONNX export and validation

The float baseline was exported with opset 17 and a dynamic batch dimension. ONNX Runtime uses `CPUExecutionProvider`.

| Validation item | Result |
|---|---:|
| Maximum absolute PyTorch-ONNX difference | 6.199e-6 |
| Required maximum | 1.0e-4 |
| ONNX output shape | 8 x 10 |
| Median ONNX Runtime latency, batch 8 | 1.019 ms |
| ONNX file size | 3,991,523 bytes |

The maximum output difference is below the required tolerance, so the exported graph numerically agrees with the PyTorch source for the validation batch. The ONNX model was loaded and executed by ONNX Runtime rather than only checked as a file.

## Seven-variant comparison

| Variant | Precision | Accuracy | Median latency | Serialized size |
|---|---|---:|---:|---:|
| Baseline | FP32 | 92.29% | 0.348 ms | 3.808 MiB |
| Pruned | FP32 | 92.60% | **0.243 ms** | 1.821 MiB |
| Distilled | FP32 | 91.58% | **0.212 ms** | 0.363 MiB |
| Dynamic quant | INT8 dynamic | 92.32% | 0.816 ms | 1.222 MiB |
| Static quant | INT8 static | 92.33% | 1.350 ms | 0.959 MiB |
| Pruned + quant | INT8 static | **92.63%** | 1.185 ms | 0.462 MiB |
| Distilled + quant | INT8 static | 91.64% | 1.108 ms | **0.097 MiB** |

![Accuracy versus CPU latency](results/accuracy_vs_latency.png)

![Accuracy versus serialized size](results/accuracy_vs_size.png)

The pruned FP32 model is the best result for this machine when latency and accuracy matter together. Pruned + quant has the highest measured accuracy and is 87.9% smaller than the baseline, but its INT8 kernel path is slower here. Distilled + quant is the smallest model at about 100 KiB and loses 0.65 percentage points against the baseline.

## Deployment choices

| Platform | Selected variant | Reason |
|---|---|---|
| Cloud | Pruned FP32 | It is faster and smaller than the baseline while recording slightly higher accuracy. |
| Edge | Pruned FP32 | The measured 0.243 ms latency is the best high-accuracy trade-off on this Apple CPU. |
| Mobile | Pruned + quant | The 0.462 MiB size and 92.63% accuracy justify the slower measured latency when storage matters. |
| TinyML | Distilled + quant candidate | It is only 0.097 MiB, but this PyTorch `qnnpack` artifact is not a validated microcontroller deployment. Operator support, runtime memory, and conversion to a TinyML runtime still need verification. |

The platform choice depends on the measured backend. A different CPU or a runtime with better INT8 kernels could change the latency ranking.

## Individual project milestone

The manual also requires the individual project's data pipeline, trained baseline model, and `metrics.json` to be committed. The current HearSafe proposal still records instructor approval as pending. The project milestone has therefore not been implemented or committed in this Lab 8 work. It should begin only after the instructor confirms the project topic.

## Reproduction

From the repository root, with the Lab 7 checkpoints present, run:

```bash
python -m lab08.src.run_all
```

The command regenerates the manual quantization analysis, seven-variant comparison, model artifacts, ONNX validation evidence, metadata, and trade-off plots. No commit or GitHub push is performed by the workflow.
