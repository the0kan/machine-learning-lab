# HearSafe

[Open the live analyzer](https://the0kan.github.io/machine-learning-lab/) · [Read the study](report/HearSafe_Final_Report.md) · [Sample credits](web/credits.txt)

HearSafe is Okan Ozkan's individual Machine Learning project for
`CYI5SE039CY`. It recognizes 50 everyday sound categories from five-second
audio, including human speech, coughing, alarms, animals, weather, vehicles,
household activity, and mechanical sounds. The model is designed for local CPU
inference under the project's 5 MiB and 50 ms deployment constraints.

## Dataset

The 2,360-clip dataset contains:

- 1,960 recordings from 49 ESC-50 categories;
- 400 speech recordings sampled evenly from eight Mini Speech Commands groups;
- 40 recordings per ESC-50 class and 80 speech recordings in each of five folds.

Speech speakers are assigned deterministically to one fold, so recordings from
the same parsed speaker ID cannot cross the training/validation boundary.

`project/src/build_combined_metadata.py` creates the deterministic combined
metadata without copying raw audio into the repository. ESC-50's `insects`
category is omitted to keep the total at 50 after adding general speech.

## Measured results

All quality numbers use five-fold out-of-fold evaluation.

| Model | Accuracy | Macro-F1 | Macro-F1 population SD |
|---|---:|---:|---:|
| Most frequent | 0.1695 | 0.0058 | 0.0000 |
| Balanced Log-Mel logistic regression | 0.4780 | 0.3647 | 0.0311 |
| Compact CNN | **0.6826** | **0.6149** | **0.0435** |

The 92,258-parameter CNN improves macro-F1 by 25.02 percentage points over the
linear baseline. Speech recall is 0.9775; coughing recall is 0.500 and sneezing
recall is 0.800. The wider 50-class task is materially harder than the original
ten-class experiment, so these results must not be compared as if the label
spaces were identical.

## Deployment evidence

| Model | Macro-F1 | TorchScript size | CPU pipeline median |
|---|---:|---:|---:|
| FP32 | **0.6149** | 406,308 bytes | **1.99 ms** |
| Static INT8 | 0.6058 | **134,368 bytes** | 2.28 ms |

INT8 reduces storage by about two thirds, but it does not meet the original
0.75 quality gate and is slightly slower on the measured Apple CPU. HearSafe
therefore recommends FP32. The final FP32 artifact is 406,175 bytes and was
trained on all 2,360 clips for 28 epochs. Its expected generalization is reported
from cross-validation, not from its training score.

The strict selective-accuracy threshold is 0.5719. It accepts 50.3% of
out-of-fold examples with 88.9% selective accuracy. For the interactive demo,
the explicit balanced open-set calibration uses 0.4266 instead: known-class
coverage is 68.0% and rejection of the held-out unknown category is 67.5%.
Low-confidence results still display the model's best guess with a warning.

A separate open-set check uses 40 excluded ESC-50 `insects` clips. It obtains
0.667 AUROC and rejects 77.5% of those clips at the stricter threshold. This
is useful evidence, but one held-out category cannot represent every unknown
sound. A larger teacher also improves a compact distilled student from 0.5816
to 0.6339 macro-F1 on fold 1; this is reported as an ablation and is not used as
the final deployment claim because it has not been repeated on all five folds.
A frozen ImageNet-pretrained MobileNetV3-Small spectrogram feature extractor
reaches 0.6669 macro-F1 and 0.7182 accuracy on the same fold. This transfer-
learning result is likewise a one-fold ablation, not the five-fold deployment
score.

### Optional AudioSet hybrid demo

Real microphone sounds differ strongly from the small curated ESC-50 training
set. The local demo therefore optionally combines the official compact model
with a frozen AudioSet-pretrained YAMNet tagger. On all 2,360 held-out records,
this hybrid reaches **0.6914 macro-F1** and **0.7462 accuracy**, compared with
0.6149 and 0.6826 for the compact CNN. Coughing recall improves from **0.500 to
0.875**, dog recall reaches 0.975, and speech recall is 1.000. YAMNet adds 14.8
ms median auxiliary inference time.

The 16.1 MB auxiliary ONNX file is an optional interactive-demo enhancement and
does not replace the official 406 KB compact artifact or its 5 MiB deployment
claim. When the asset is absent, inference automatically falls back to the
compact model.

## Robustness

| Condition | Macro-F1 | Coverage |
|---|---:|---:|
| Clean | 0.615 | 50.3% |
| 25% amplitude | 0.614 | 52.2% |
| 500 ms shift | 0.427 | 32.2% |
| White noise, 20 dB SNR | 0.411 | 43.2% |
| White noise, 10 dB SNR | 0.223 | 43.5% |

The model is amplitude-tolerant but sensitive to time shift and noise. These
are deterministic stress tests, not independent real-world validation.

## Reproduce

Download ESC-50 and Mini Speech Commands under the ignored `data/` directory,
then run:

```bash
python -m project.src.build_combined_metadata
python -m project.src.prepare_data
python -m project.src.run_baselines
python -m project.src.run_cnn
python -m project.src.run_deployment
python -m project.src.run_final_model
python -m project.src.run_robustness
python -m project.src.run_ood_evaluation
python -m project.src.run_distillation
python -m project.src.run_transfer_learning
python -m project.src.download_yamnet
python -m project.src.run_hybrid_evaluation
```

Run the local microphone/upload demo:

```bash
uvicorn project.demo.app:app --host 127.0.0.1 --port 8877
```

The demo records in the browser or accepts a WAV upload, draws the live waveform
and input level, shows the top three matches and unknown score, and adds a
log-Mel spectrogram plus a windowed timeline for recordings up to 60 seconds.
No recording is sent to a third-party service.

## Limitations

- Fifty labels still do not cover every sound or overlapping sound event.
- The speech class contains English command recordings and is not speech
  recognition, transcription, or speaker identification.
- ESC-50 and Mini Speech Commands are curated datasets and may not represent the
  user's microphone, room, language, distance, or background noise.
- `unknown_sound` is confidence rejection, not a trained unknown class.
- HearSafe is an educational prototype, not an emergency or medical system.

## Browser deployment

GitHub Pages serves the trained FP32 network and an optional YAMNet model through ONNX Runtime Web. The first hybrid run downloads about 32 MB including the runtime. Inference and recording stay in the browser. The browser build uses a real-valued Fourier convolution and fixed pooling windows to reproduce the training features and classifier. The compact graph is 4.49 MiB including the Fourier coefficients. The auxiliary model is outside the compact model budget. Browser decoding and device microphones can change scores.

The library contains one training example per class. These clips illustrate behavior and do not measure held-out accuracy. The four quick examples run in Chromium during deployment. Feedback is session-only. The quiz, recording and CSV features work without a hosted Python API.

From the repository root, preview the committed models without training or downloading a dataset.

```sh
npm install --prefix tmp/web --ignore-scripts onnxruntime-web@1.20.1
python3 project/web/build.py tmp/web/node_modules
python3 -m http.server 8812 --bind 127.0.0.1 --directory tmp/pages
```

To regenerate the graph after training and downloading YAMNet, run the modules `project.web.export`, `project.web.resample` and `project.web.samples` with Python from the repository root. See [credits](web/credits.txt) for the source and licence of each recording. The ESC-50 collection is for non-commercial use.
