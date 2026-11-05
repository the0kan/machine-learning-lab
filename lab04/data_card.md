# Data Card: UCI Adult

## Dataset overview

The dataset contains 48,842 rows, 14 input features, and one binary income label. The task is to predict whether annual income is greater than USD 50,000. The data was extracted from the 1994 United States Census database and is distributed through the UCI Machine Learning Repository and OpenML.

## Source and license

- UCI Adult dataset: https://archive.ics.uci.edu/dataset/2/adult
- DOI: https://doi.org/10.24432/C5XW20
- OpenML loader: `fetch_openml(name='adult', version=2, as_frame=True)`
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)

## Schema and missing values

The inputs contain six integer features and eight categorical features. OpenML exposes the original question-mark missing markers as missing values. The raw missing counts were `{"native-country": 857, "occupation": 2809, "workclass": 2799}`. Validation reports these values and does not remove rows.

## Processing

The data is split 70/30 with stratification before any cleaning. Exact duplicates are removed only from the training partition. Numeric values are clipped to the training partition's 1st and 99th percentiles and then median-imputed. Categorical values are mode-imputed and one-hot encoded. All learned preprocessing is fitted on training data only. The derived-feature variant adds `capital_net` and `hours_per_age`.

## Baseline results

- Without derived features: accuracy 0.8544, F1 0.6614
- With derived features: accuracy 0.8580, F1 0.6703

## Label quality

The duplicate-conflict audit found 5 duplicate feature groups with conflicting labels, covering 10 rows. A seeded sample of 50 rows is stored for manual comparison with the data dictionary. The range-based review found 0 impossible values in that sample.

## Known biases and limitations

The data reflects the United States in 1994 and should not be treated as representative of current populations or labor markets. The target is imbalanced toward `<=50K`. Features such as race, sex, relationship, and marital status can encode historical and structural discrimination. The USD 50,000 threshold and the available features are an incomplete representation of socioeconomic status. Accuracy and F1 do not establish fairness across demographic groups.

## Privacy concerns

The released records omit direct names, but combinations of demographic, employment, age, and location-related attributes can act as quasi-identifiers. The data should not be used to make high-stakes decisions about individuals. Derived or exported data should retain access controls and avoid attempts at re-identification.

## Reproducibility and integrity

- Random seed: 42
- Configuration: `lab04/config.yaml`
- Fitted transformer: `lab04/results/preprocessor.joblib`
- Processed-data SHA256: `0a6b07baea79b113a564cf9619bb27cff9e37d0ccdf21f651b4d93b7506fa981`
- One-command run: `python lab04/src/run_pipeline.py --config lab04/config.yaml`
