# HearSafe Data Card

## Sources and scope

HearSafe uses 1,960 clips from 49 categories in ESC-50 and 400 clips from the
Mini Speech Commands excerpt. ESC-50 provides 2,000 five-second mono recordings
across 50 categories under CC BY-NC. Speech Commands is distributed under CC BY
4.0; the mini excerpt contains one-second English command recordings.

The combined task has 50 classes and 2,360 records. Each ESC-50 class contains
40 records, while the deliberately broader speech class contains 400. Every
fold contains eight records per ESC-50 class and 80 speech records. The exact
ordered label list is versioned in `project/config.yaml`.

## Speech sampling

The `speech` class contains ten deterministic files from each of eight command
groups in every fold: down, go, left, no, right, stop, up, and yes. A stable hash
of the filename's speaker ID assigns all clips from a speaker to one fold. This
makes speech acoustically broader while preventing speaker leakage.

## Leakage controls

- ESC-50's official `fold` column is preserved.
- Speech files are assigned deterministically with 80 examples per fold, with
  no parsed speaker ID shared across folds.
- Each cross-validation run trains on four folds and validates on the fifth.
- Feature caches retain filenames and are invalidated when the ordered records
  change.
- Augmentation is applied only to training features.
- The confidence threshold is selected from aggregated out-of-fold predictions.

## Preprocessing

Audio is resampled to 22,050 Hz, converted to mono float32, padded or cropped to
five seconds, and transformed into a normalized 64-bin log-Mel spectrogram.
Training uses time/frequency masking, random time rolls, and feature noise. An
inverse-frequency sampler prevents the larger speech class from dominating
optimization.

## Limitations

- Speech examples are short English commands, not free-form multilingual speech.
- The speech source differs from ESC-50 in duration and recording protocol.
- Even 400 short speech clips are insufficient to represent all languages and
  microphones; the 40 examples in each environmental class are also limited.
  speakers, rooms, distances, reverberation, and overlapping events.
- Class balance in this dataset does not represent real-world prevalence.
- Raw data licenses and source attribution must remain attached to the original
  datasets; raw audio is excluded from version control.
