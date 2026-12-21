# HearSafe Model Card

## Intended use

HearSafe is an educational, local environmental-sound classifier. Given up to
five seconds of audio, it returns one of 50 labels, confidence, a calibrated
accept/reject decision, and local processing time. It includes a broad `speech`
class but does not transcribe speech or identify speakers.

## Model

The compact CNN consumes normalized 64-bin log-Mel spectrograms. Three
convolution/batch-normalization/ReLU/pooling stages feed adaptive pooling and a
two-layer classifier. The model has 92,258 trainable parameters.

## Evaluation

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Most frequent | 0.1695 | 0.0058 |
| Balanced Log-Mel logistic regression | 0.4780 | 0.3647 |
| Compact CNN | **0.6826** | **0.6149** |

Evaluation uses five-fold out-of-fold predictions. Speech recall is 0.9775,
coughing is 0.500, and sneezing is 0.800. Helicopter and door creaks are among
the weakest classes and should not be treated as reliable safety detections.

## Deployment

| Variant | Macro-F1 | Serialized size | Pipeline median |
|---|---:|---:|---:|
| FP32 | **0.6149** | 406,308 bytes | **1.99 ms** |
| Static INT8 | 0.6058 | **134,368 bytes** | 2.28 ms |

FP32 is recommended because INT8 misses the original 0.75 quality gate and does
not improve latency on the measured Apple CPU. Both variants satisfy the fixed
5 MiB size and 50 ms CPU-latency constraints.

The final FP32 artifact was trained on all 2,360 records for 28 epochs. It has no
independent test score; five-fold metrics are the generalization evidence.

## Confidence rejection

The strict selective-accuracy threshold is 0.5719, giving 50.3% coverage and
88.9% selective accuracy. The interactive demo instead uses the explicit
balanced OOD threshold of 0.4266, giving 68.0% known coverage and 67.5% unknown
rejection on its calibration evidence. Below threshold, the UI shows the raw
best guess but clearly marks it as low confidence. `unknown_sound` remains a
confidence decision, not a learned unknown category.

An explicit open-set check against 40 excluded `insects` recordings gives 0.667
AUROC and 77.5% rejection at the deployment threshold. The check is stronger
than confidence alone but remains too narrow to guarantee general unknown-sound
rejection. A one-fold knowledge-distillation ablation improves the compact
student from 0.5816 to 0.6339 macro-F1; it is not deployed without a complete
five-fold replication.

A frozen ImageNet-pretrained MobileNetV3-Small backbone with a balanced linear
classifier reaches 0.6669 macro-F1 and 0.7182 accuracy on fold 1. This is a
transfer-learning feasibility result only; it is not comparable to the complete
five-fold deployment score until all folds are evaluated.

## Optional microphone hybrid

For the local interactive demonstration only, a frozen 521-class
AudioSet-pretrained YAMNet ONNX model can contribute mapped sound-event scores.
The hybrid is evaluated on all 2,360 held-out records: accuracy is 0.7462,
macro-F1 is 0.6914, and coughing recall improves from 0.500 to 0.875. Median
YAMNet inference is 14.8 ms. Its 16.1 MB file exceeds the original 5 MiB artifact
gate, so it remains an optional demo assistant; the official deliverable is the
406 KB compact FP32 model.

## Risks and prohibited interpretations

- Do not use the model for emergency response, surveillance, diagnosis, or
  medical decisions.
- A high-confidence label can still be wrong, especially in noise or with
  overlapping sounds.
- Speech coverage is not language understanding and must not be described as
  speech recognition.
- The model is not validated for demographic fairness, distant microphones, or
  deployment outside the tested CPU environment.
