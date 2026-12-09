# Lab 9 Controlled Benchmark Protocol

This protocol is fixed before collecting the final measurements.

## Workload and model

- Model: the FP32 Fashion-MNIST `TeacherCNN` baseline saved by Lab 8.
- Primary workload: CPU inference for one normalized `1 x 28 x 28` image.
- Runtime comparison: the same zero-valued input, model weights, warm-up count, and timed count for PyTorch and ONNX Runtime.
- Device: CPU only. PyTorch uses inference mode and ONNX Runtime uses `CPUExecutionProvider`.

## Reproducibility controls

- Random seed: 42 for Python, NumPy, and PyTorch.
- Warm-up: 10 untimed calls before each final inference measurement series.
- Timed repetitions: 100 calls per final inference series.
- Timing clock: `time.perf_counter`, reported in milliseconds.
- Final host condition: laptop connected to AC power, no deliberate high-load background task, and the same terminal session for all measurements.
- Cold start: the first call before warm-up is measured separately and excluded from warm percentiles.

## Reported statistics

- Single-sample latency: every raw sample plus p50, p95, p99, mean, and population standard deviation.
- Cold-start effect: first-call latency divided by warm p50.
- Throughput: `batch_size / median_batch_seconds` for batch sizes 1, 2, 4, 8, 16, 32, 64, and 128.
- Thread scaling: batch 128 with 1, 2, 4, 8, and 14 CPU threads. Observed speedup is measured relative to one thread; ideal speedup equals the thread count.
- Runtime comparison: the absolute gap between PyTorch and ONNX Runtime medians is compared with the larger within-runtime population standard deviation. The gap is called larger than run-to-run variation only when it exceeds that threshold.

## Roofline-style experiment

- Square FP32 matrices: 128, 256, 512, 1024, and 2048.
- Matrix multiplication work: `2 * n^3` FLOPs.
- Element-wise addition traffic: `3 * 4 * N` bytes for two reads and one write.
- Each size uses 3 warm-ups and 10 timed repetitions; medians are reported.
- Published memory ceiling: 273 GB/s for the 14-core Apple M4 Pro, from Apple's MacBook Pro technical specification.
- Apple does not publish an official CPU FP32 FLOP peak for this chip. The report therefore identifies the maximum measured matrix-multiplication rate as an empirical compute ceiling rather than presenting an invented theoretical number.
- Bound classification compares arithmetic intensity with the ridge point formed by the empirical compute ceiling and the published memory ceiling.

## Energy and carbon

- CodeCarbon offline mode uses country code `POL`.
- CodeCarbon uses a fixed 30 W CPU-power assumption so the estimate can run without privileged macOS `powermetrics` access. Apple does not publish an official M4 Pro CPU TDP, so the final report treats this assumption as a material limitation rather than a direct power measurement.
- Training workload: one full epoch on the deterministic 55,000-image Fashion-MNIST training split, including validation.
- Inference workload: one complete pass over the official 10,000-image test set.
- Energy and CO2 values are estimates derived from CodeCarbon's hardware and grid-intensity model, not measurements from an external power meter.

## Output policy

- Raw measurements are retained in CSV files.
- Summaries and machine metadata are retained in JSON files.
- Plots are regenerated from the CSV evidence rather than manually edited.
- No result is removed merely because it is slower or unexpected.
