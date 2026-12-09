# Individual Project Proposal: HearSafe

## Compact Environmental Sound Alert Assistant

**Student:** Okan Ozkan<br>
**Student ID:** 79841<br>
**Course:** Machine Learning [CYI5SE039CY]

[One-page proposal PDF](OzkanOkan_79841_MachineLearning_IndividualProjectProposal.pdf)

## Problem

HearSafe will be a compact environmental sound recognition system designed to support people with hearing difficulties or users wearing noise-isolating headphones. It will analyze a five-second audio clip and identify one of ten attention-relevant sounds: siren, car horn, door knock, clock alarm, crying baby, glass breaking, dog, thunderstorm, fireworks, or helicopter. The system will return the predicted sound, confidence score, and inference time. When confidence is below a threshold selected from validation predictions, it will return `unknown sound` instead of forcing an unreliable alert.

## Dataset and evaluation

The project will use the publicly available [ESC-50 environmental sound dataset](https://github.com/karolpiczak/ESC-50). ESC-50 contains 2,000 labeled five-second mono WAV recordings in 50 balanced classes and provides five predefined folds. The project will use the ten classes listed above and preserve the official folds for cross-validation so that related recordings do not leak across evaluation splits. Audio will be converted into log-Mel spectrograms. Time shifting, gain changes, background noise, and limited pitch or speed changes will be applied only to training folds. ESC-50 is distributed under CC BY-NC, with clip-level attribution provided by the dataset.

The primary quality metric will be macro-F1 because every sound class should contribute equally to the score. The target is at least **0.75 macro-F1** across the ten selected classes. Per-class recall, accuracy, and the confusion matrix will also be reported so that weak or frequently confused alerts remain visible.

## Model and experiment plan

The baseline will be a compact two-dimensional CNN trained on log-Mel spectrograms. Five-fold cross-validation will be used to estimate performance across the official splits. MLflow will record the reproducible configuration, fold metrics, model artifacts, and final system measurements. A small demonstration will accept a WAV file and return the predicted sound, confidence, and inference time.

## Deployment constraints

The final model is intended for CPU execution on a laptop, mobile, or edge-class device. It must satisfy both limits below:

- serialized model size no greater than **5 MB**;
- median end-to-end preprocessing and batch-one inference latency no greater than **50 ms** after warm-up, excluding the five-second audio recording period.

Latency will be measured over repeated runs and reported with the Python, PyTorch, operating-system, and processor versions.

## Planned optimization and success criteria

The primary optimization will be **post-training static INT8 quantization** using representative training-fold samples for calibration. The FP32 and INT8 models will be compared under the same protocol using macro-F1, per-class recall, serialized model size, and warmed-up CPU latency. Quantization-aware training will be considered only if static quantization exceeds the permitted quality loss.

The project succeeds if the optimized model reaches at least 0.75 macro-F1, remains within three percentage points of the floating-point baseline, stays below 5 MB, and completes preprocessing plus inference within 50 ms. The final submission will include the reproducible training configuration, MLflow runs, fold-level results, optimized model, latency and size measurements, demonstration, and model card.
