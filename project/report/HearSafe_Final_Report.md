# HearSafe: Compact 50-Class Sound Classification

**Student:** Okan Ozkan  
**Student ID:** 79841  
**Course:** Machine Learning — CYI5SE039CY

## Abstract

HearSafe classifies 50 everyday sound categories from five-second audio. The
dataset combines 49 ESC-50 classes with a general speech class constructed from
Mini Speech Commands, producing 2,360 records across five folds. A compact CNN
reaches 0.6149 mean macro-F1 versus 0.3647 for balanced log-Mel logistic
regression and 0.0058 for a most-frequent baseline. Human speech recall is
0.9775. The recommended FP32 TorchScript artifact is approximately 397 KiB and
has a 1.99 ms median CPU pipeline time, satisfying the fixed 5 MiB and 50 ms
deployment constraints.

## Problem and success criteria

The system accepts an uploaded or browser-recorded WAV clip and returns a sound
label, confidence, and rejection decision. The expanded task includes human,
animal, domestic, natural, and mechanical sounds. Macro-F1 is primary because
all classes matter equally. Fixed deployment criteria are model size below 5
MiB and warmed batch-one CPU processing below 50 ms.

## Data and validation

The dataset contains 1,960 ESC-50 clips and 400 speech examples sampled evenly
from eight Mini Speech Commands groups. Every environmental class has 40
records; every fold has eight of each plus 80 speech recordings. ESC-50's
official folds are preserved, and a stable speaker hash keeps every parsed
speech speaker in one fold. Raw audio is excluded from version control.

All waveforms are converted to mono, resampled to 22,050 Hz, padded or cropped
to five seconds, and transformed into normalized 64-bin log-Mel spectrograms.
Only training features receive time/frequency masks, random time rolls, and
feature noise. Inverse-frequency sampling protects minority environmental
classes from the larger speech class.

## Baselines and compact CNN

| Model | Accuracy | Macro-F1 | Macro-F1 SD |
|---|---:|---:|---:|
| Most frequent | 0.1695 | 0.0058 | 0.0000 |
| Balanced log-Mel logistic regression | 0.4780 | 0.3647 | 0.0311 |
| Compact CNN | **0.6826** | **0.6149** | **0.0435** |

The CNN improves macro-F1 by 25.02 percentage points over logistic regression.
Its 92,258 parameters remain comfortably inside the edge-deployment budget.
Speech recall is 0.9775, while coughing and sneezing reach 0.500 and 0.800.
Helicopter and door-creak examples remain difficult.

## Optimization and deployment

| Variant | Macro-F1 | TorchScript size | Pipeline median |
|---|---:|---:|---:|
| FP32 | **0.6149** | 406,308 bytes | **1.99 ms** |
| Static INT8 | 0.6058 | **134,368 bytes** | 2.28 ms |

INT8 reduces size substantially but is slightly slower and does not meet the
original 0.75 optimized-quality gate. FP32 is therefore recommended. The final
FP32 artifact uses all 2,360 records and a 28-epoch budget selected as the
median best epoch across the five cross-validation runs.

The strict 0.5719 threshold gives 50.3% coverage and 88.9% selective accuracy.
The interactive demo uses the explicit balanced open-set threshold of 0.4266,
which gives 68.0% known coverage and 67.5% rejection of 40 excluded `insects`
clips. Their overall known/unknown AUROC is 0.667. Below threshold, the demo
still presents the raw best guess with a low-confidence warning; neither setting
is certified open-set recognition.

A one-fold knowledge-distillation ablation improves the compact student from
0.5816 to 0.6339 macro-F1 using a 361,618-parameter teacher. This positive result
is not used as the deployment score because it has not been repeated across all
five folds.

A frozen ImageNet-pretrained MobileNetV3-Small feature extractor followed by a
balanced linear classifier reaches 0.6669 macro-F1 and 0.7182 accuracy on fold
1. This transfer-learning feasibility result also requires full five-fold
replication before it can replace the deployment model.

For real microphone robustness, the demonstration can optionally combine the
compact predictions with a frozen AudioSet-pretrained YAMNet tagger. Across all
2,360 held-out examples, the hybrid reaches 0.6914 macro-F1 and 0.7462 accuracy;
coughing recall rises from 0.500 to 0.875. YAMNet adds a 14.8 ms median inference
stage. Its 16.1 MB file exceeds the official 5 MiB artifact gate, so it is a
demo enhancement rather than a replacement for the 406 KB compact deliverable.

## Robustness and limitations

| Condition | Macro-F1 | Coverage |
|---|---:|---:|
| Clean | 0.615 | 50.3% |
| 25% amplitude | 0.614 | 52.2% |
| 500 ms shift | 0.427 | 32.2% |
| White noise, 20 dB | 0.411 | 43.2% |
| White noise, 10 dB | 0.223 | 43.5% |

The model is robust to gain reduction but sensitive to timing and noise. The
speech data contains short English commands and does not establish multilingual
speech recognition. Fifty labels still cannot cover arbitrary sounds or mixed
events. HearSafe is an educational prototype and must not be used as an
emergency, surveillance, or medical system.

## Reproducibility

One YAML file fixes class order, audio settings, architecture, training values,
paths, and seed. Generated metadata, five-fold metrics, per-class recall,
confusion matrices, deployment measurements, robustness results, open-set
evaluation, distillation and transfer-learning ablations, final model history, and TorchScript
artifacts are saved by the versioned pipeline. The local demo adds live
microphone recording, top-three predictions, an unknown score, log-Mel input
view, and a windowed timeline for recordings up to 60 seconds.

## References

1. K. J. Piczak, “ESC: Dataset for Environmental Sound Classification,” ACM Multimedia, 2015.
2. P. Warden, “Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition,” 2018.
3. PyTorch documentation: https://pytorch.org/docs/stable/
