# Lab 4: Data Pipeline and Quality

## Problem definition

The task is to predict whether an adult's annual income exceeds USD 50,000 using the 14 inputs in the UCI Adult dataset. Six inputs are numerical and eight are categorical, covering age, education, employment, family relationships, demographic attributes, capital activity, working hours, and country. The model output is a binary income label. Accuracy is reported for overall correctness, while F1 is the main metric because the `>50K` class is less frequent and accuracy alone can hide weak positive-class performance.

The pipeline must be reproducible and must prevent information from the test partition from influencing training. For that reason, the 70/30 stratified split is created before imputation, outlier handling, duplicate removal, encoding, or model fitting. Learned preprocessing values, including medians, modes, and clipping thresholds, come only from the training partition. The test partition remains untouched apart from applying the already fitted transformer. Validation must expose missing values, range problems, duplicates, and label conflicts instead of silently discarding records. The final artifacts must also document historical bias and privacy risks because the data includes sensitive demographic attributes. A fixed random seed, versioned configuration, saved transformer, deterministic output hash, and one-command entry point make the experiment repeatable and auditable.

## Dataset and ingestion

The dataset is loaded with `fetch_openml(name='adult', version=2, as_frame=True)`. The ingestion stage only reads and records the source frame. It logs 48,842 rows and 15 columns, consisting of 14 inputs and the income label. No row is modified or removed during ingestion.

## Validation

The schema check confirmed the six required integer inputs, eight categorical inputs, and categorical income label. All required columns were present and there were no unexpected columns or type violations. The observed ranges matched the manual:

- `age`: 17 to 90
- `hours-per-week`: 1 to 99
- `capital-gain`: 0 to 99,999
- `capital-loss`: 0 to 4,356

There were no range violations. OpenML converts the source dataset's `?` markers to missing values. The raw frame contained 2,799 missing `workclass` values, 2,809 missing `occupation` values, and 857 missing `native-country` values. These were reported and retained for preprocessing. The full validation evidence is in `results/validation_report.md` and `results/validation_report.json`.

## Leakage-free cleaning and transformation

The data was split 70/30 with stratification and `random_state=42` before cleaning. This produced 34,189 training rows and 14,653 test rows. Twenty-four exact duplicates were removed from the training partition only, leaving 34,165 training rows. The test partition was not deduplicated or otherwise fitted against.

Numeric features were clipped to the 1st and 99th percentiles learned from the training partition, median-imputed, and standardized. Categorical features were mode-imputed and one-hot encoded with unknown-category handling. The fitted derived-feature transformer is stored in `results/preprocessor.joblib`.

## Derived features and baseline

Two deterministic features were added:

- `capital_net = capital-gain - capital-loss`
- `hours_per_age = hours-per-week / (age - 16)`

A Logistic Regression baseline used the same split and preprocessing protocol for both variants.

| Variant | Test accuracy | Test F1 | Transformed features |
|---|---:|---:|---:|
| Without derived features | 0.8544 | 0.6614 | 105 |
| With derived features | **0.8580** | **0.6703** | 107 |

The derived features improved accuracy by 0.0036 and F1 by 0.0089. The comparison therefore supports keeping both features for this baseline.

## Label-quality audit

All 14 input columns were grouped to find identical feature rows with different income labels. The audit found 54 duplicate feature groups, including 5 groups with conflicting labels and 10 rows in those conflicting groups. The affected records are stored in `results/duplicate_conflicts.csv` and were reported rather than silently resolved.

A seeded sample of 50 rows was checked row by row against the official UCI Adult data dictionary. The review covered numeric ranges, every categorical value, the `education` to `education-num` mapping, and the missing-value policy. Missing values appeared only in the allowed `workclass`, `occupation`, and `native-country` fields. No impossible values were found. The sampled records are stored in `results/manual_recheck_50.csv`, and the individual review decisions with source-row indices are stored in `results/manual_review_evidence.csv`.

## Integrity and reproducibility

The canonical processed train/test matrices and labels have SHA256:

```text
0a6b07baea79b113a564cf9619bb27cff9e37d0ccdf21f651b4d93b7506fa981
```

The experiment is configured in `lab04/config.yaml`. Run the complete workflow from the repository root with:

```bash
python lab04/src/run_pipeline.py --config lab04/config.yaml
```

The command regenerates ingestion evidence, validation reports, fitted artifacts, baseline results, label-quality evidence, the processed-data hash, and `data_card.md`.

## Conclusion

The pipeline satisfies the required split-before-cleaning rule and keeps every fitted preprocessing decision inside the training partition. The derived features provided a small but consistent improvement in both requested metrics. The duplicate-conflict audit also shows why data quality cannot be reduced to missing-value and range checks: records can pass the schema while still carrying contradictory labels.
