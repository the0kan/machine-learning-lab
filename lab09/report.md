# Lab 09: Controlled Benchmarking and Acceleration

**Student:** Okan Ozkan<br>
**Student ID:** 79841

## 1. Benchmark protocol and environment

The [benchmark protocol](protocol.md) was fixed before the final measurements. The workload is CPU inference with the FP32 Fashion-MNIST `TeacherCNN` produced in Lab 8. The seed is 42, each final latency series uses 10 warm-up calls and 100 timed calls, and cold start is measured separately. The final run was launched only after `pmset` confirmed AC power. The controlled-condition record is saved in `results/benchmark_conditions.txt`.

The host was a MacBook Pro with an Apple M4 Pro (14 CPU cores: 10 performance and 4 efficiency), 24 GB RAM, macOS arm64, Python 3.11.8, and PyTorch 2.3.1. CPU inference was used throughout. No result was removed because it was slow or non-monotonic.

## 2. Single-sample latency

| Statistic | Latency (ms) |
|---|---:|
| Cold start | 1.169 |
| p50 | 0.408 |
| p95 | 0.784 |
| p99 | 1.460 |
| Mean | 0.478 |
| Population standard deviation | 0.209 |

The first call was **2.87x** the warm p50, showing a measurable cold-start effect. The cold call is reported separately and is not included in the warm percentiles. The p99 exceeds the single cold-start sample because a small number of warm calls also experienced operating-system or runtime scheduling delay.

![Single-sample latency distribution](results/latency_histogram.png)

Raw evidence: `results/latency_samples.csv` and `results/latency_summary.json`.

## 3. Throughput scaling with batch size

| Batch | p50 latency (ms) | Throughput (items/s) |
|---:|---:|---:|
| 1 | 0.413 | 2,423.63 |
| 2 | 0.769 | 2,601.84 |
| 4 | 1.623 | 2,465.20 |
| 8 | 2.485 | 3,219.40 |
| 16 | 8.224 | 1,945.59 |
| 32 | 13.534 | 2,364.36 |
| 64 | 21.110 | 3,031.68 |
| 128 | 33.081 | **3,869.24** |

Throughput was non-monotonic: it fell sharply at batch 16 and then recovered. The highest value occurred at batch 128 and was 1.60x the batch-1 throughput. Therefore throughput did **not** reach a stable plateau inside the required range, although larger batches also increased per-batch latency. Reporting the dip is important because batch scaling depends on kernel selection, cache behavior, and runtime scheduling rather than batch size alone.

![Throughput against batch size](results/batch_throughput.png)

## 4. CPU thread scaling

The fixed workload was batch 128. Speedup is relative to the one-thread median.

| Threads | Median latency (ms) | Observed speedup | Ideal speedup | Efficiency |
|---:|---:|---:|---:|---:|
| 1 | 49.848 | 1.000 | 1 | 100.0% |
| 2 | 38.389 | 1.298 | 2 | 64.9% |
| 4 | 33.263 | 1.499 | 4 | 37.5% |
| 8 | **31.363** | **1.589** | 8 | 19.9% |
| 14 | 32.295 | 1.544 | 14 | 11.0% |

Scaling was far below ideal and stopped improving after eight threads. Fourteen threads were slightly slower than eight, consistent with synchronization, memory, and efficiency-core overhead dominating this small CNN workload.

![Observed and ideal CPU speedup](results/thread_speedup.png)

## 5. Roofline-style classification

Apple publishes **273 GB/s** memory bandwidth for this 14-core M4 Pro configuration. Apple does not publish an official CPU FP32 FLOP peak, so inventing a theoretical number would be misleading. The maximum measured matrix-multiplication rate, **2,872.65 GFLOP/s**, is used as an empirical compute ceiling. Together these values give an empirical ridge point of **10.52 FLOP/byte**.

| Workload | Size | Arithmetic intensity (FLOP/byte) | Achieved GFLOP/s | Achieved GB/s | Classification |
|---|---:|---:|---:|---:|---|
| Matmul | 128 | 21.33 | 991.76 | 46.49 | Compute-bound |
| Matmul | 256 | 42.67 | 1,331.10 | 31.20 | Compute-bound |
| Matmul | 512 | 85.33 | 2,331.70 | 27.32 | Compute-bound |
| Matmul | 1,024 | 170.67 | **2,872.65** | 16.83 | Compute-bound |
| Matmul | 2,048 | 341.33 | 2,580.21 | 7.56 | Compute-bound |
| Add | 128 | 0.083 | 9.14 | 109.72 | Memory-bound |
| Add | 256 | 0.083 | 3.94 | 47.24 | Memory-bound |
| Add | 512 | 0.083 | 9.59 | 115.09 | Memory-bound |
| Add | 1,024 | 0.083 | 22.12 | **265.49** | Memory-bound |
| Add | 2,048 | 0.083 | 19.93 | 239.18 | Memory-bound |

All matrix multiplications lie above the empirical ridge point and are classified as compute-bound. Every element-wise addition lies well below it and is classified as memory-bound. The best achieved addition bandwidth was 97.25% of the published bandwidth, which supports the classification while remaining an application-level measurement rather than a claim about sustained bandwidth for every workload.

![Roofline-style classification](results/roofline.png)

The published bandwidth source is recorded in `results/run_metadata.json`; the raw measurements and classifications are in `results/roofline.csv`.

## 6. Energy and carbon estimates

| Workload | Duration (s) | Total energy (Wh) | CPU energy (Wh) | Estimated CO2e (g) |
|---|---:|---:|---:|---:|
| One training epoch | 58.364 | 0.3891 | 0.2432 | 0.2464 |
| Full test-set inference | 3.016 | 0.0201 | 0.0126 | 0.0127 |

CodeCarbon ran in offline mode with country code `POL`. Because privileged macOS `powermetrics` access was not used and Apple does not publish an official M4 Pro CPU TDP, the calculation uses an explicit fixed **30 W CPU-power assumption**. CodeCarbon combines this assumption, workload duration, memory estimates, and grid carbon intensity. These values are therefore model-based estimates, not readings from an external power meter. They are suitable for comparing the two recorded workloads under one stated method, but not for claiming laboratory-grade absolute energy accuracy.

Raw CodeCarbon outputs are retained in `results/codecarbon_training.csv` and `results/codecarbon_inference.csv`; the comparison table is `results/energy_summary.csv`.

## 7. PyTorch versus ONNX Runtime

Both runtimes used the same zero-valued input, model weights, CPU device, 10 warm-ups, and 100 timed calls.

| Runtime | Median latency (ms) |
|---|---:|
| PyTorch 2.3.1 | 0.497 |
| ONNX Runtime (`CPUExecutionProvider`) | **0.153** |

ONNX Runtime was **3.24x faster** at the median. The absolute median gap was 0.344 ms. The larger within-runtime population standard deviation was 0.247 ms, so the gap exceeded the predefined run-to-run variation threshold. Under this controlled protocol, the difference is large enough to treat as meaningful rather than ordinary timing noise; it should not be generalized to other models or machines without repeating the benchmark.

![PyTorch and ONNX Runtime latency](results/runtime_comparison.png)

Raw samples and the statistical decision are saved in `results/runtime_samples.csv` and `results/runtime_comparison.json`.

## 8. Conclusions and graded evidence

The results show that a single latency number is insufficient. Cold-start latency was almost three times the warm median, throughput changed non-monotonically with batch size, and CPU scaling saturated well before the maximum thread count. Roofline evidence separated high-intensity matrix multiplication from bandwidth-limited addition. ONNX Runtime delivered a statistically meaningful median improvement for this model, while the CodeCarbon results remain explicitly bounded estimates.

The graded evidence consists of:

- the pre-measurement protocol in `protocol.md`;
- raw latency, throughput, thread, roofline, runtime, and energy files in `results/`;
- percentile, scaling, roofline, and runtime plots generated from those files;
- machine and protocol metadata in `results/run_metadata.json`;
- this report's explicit limitations and statistically honest interpretations.
