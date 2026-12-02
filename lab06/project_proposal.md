# Individual Project Proposal: HearSafe

## Compact Environmental Sound Alert Assistant

**Student:** Okan Ozkan<br>
**Student ID:** 79841<br>
**Approval status:** Pending instructor approval

## Problem

HearSafe will be a compact environmental sound recognition system designed to support people with hearing difficulties. It will analyze a five-second audio clip and identify an attention-relevant sound such as a siren, car horn, door knock, clock alarm, crying baby, breaking glass, dog, thunderstorm, fireworks, or helicopter. The system will display the predicted sound and confidence score. When confidence is below a validated threshold, it will return `unknown sound` instead of forcing an unreliable alert.

## Dataset and evaluation

The project will use the ESC-50 environmental sound dataset. ESC-50 contains 2,000 labeled five-second recordings in 50 classes and provides five predefined folds. The project will use the ten classes listed above and preserve the official folds for cross-validation. Audio will be converted into log-Mel spectrograms. Time shifting, gain changes, background noise, and limited pitch or speed changes will be applied only to training data.

The primary quality metric will be macro-F1 because every sound class should contribute equally to the score. The target is at least **0.75 macro-F1** across the ten selected classes. Per-class recall, accuracy, and the confusion matrix will also be reported so that weak or frequently confused alerts remain visible.

## Model and experiment plan

The baseline will be a compact two-dimensional CNN trained on log-Mel spectrograms. Five-fold cross-validation will be used to compare results without mixing clips from the same predefined fold. MLflow will record the configuration, fold metrics, model artifacts, and final system measurements. A small demonstration will accept a WAV file and return the predicted sound, confidence, and inference time.

## Deployment constraints

The final model is intended for CPU execution on a laptop, mobile, or edge-class device. It must satisfy both limits below:

- serialized model size no greater than **5 MB**;
- median preprocessing and batch-one inference latency no greater than **50 ms** after warm-up, excluding the five-second audio recording period.

Latency will be measured over repeated runs and reported with the Python, PyTorch, operating-system, and processor versions.

## Planned optimization and success criteria

The primary optimization will be **post-training static quantization** using representative training-fold samples for calibration. The floating-point and quantized models will be compared using macro-F1, per-class recall, model size, and CPU latency. Quantization-aware training will be considered only if post-training quantization causes a large quality loss.

The project succeeds if the optimized model reaches at least 0.75 macro-F1, remains within three percentage points of the floating-point baseline, stays below 5 MB, and completes preprocessing plus inference within 50 ms. The final submission will include the reproducible training configuration, MLflow runs, fold-level results, optimized model, latency and size measurements, demonstration, and model card.
