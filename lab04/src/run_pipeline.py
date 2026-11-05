"""Run the complete reproducible Lab 4 Adult data workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import certifi
import joblib
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from lab04.src.pipeline_components import MissingTokenNormalizer, QuantileClipper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPOSITORY_ROOT / "lab04" / "config.yaml",
        help="Path to the Lab 4 YAML configuration.",
    )
    return parser.parse_args()


def resolve_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_validation_markdown(path: Path, report: dict[str, Any]) -> None:
    range_lines = "\n".join(
        f"- `{column}`: {details['count']} violations, observed {details['observed_min']} to {details['observed_max']}, allowed {details['allowed'][0]} to {details['allowed'][1]}"
        for column, details in report["range_violations"].items()
    )
    missing_lines = "\n".join(
        f"- `{column}`: {count:,} missing values"
        for column, count in report["missing_value_counts"].items()
    ) or "- No missing values"
    content = f"""# Lab 4 Validation Report

## Summary

- Status: **{report['status'].upper()}**
- Shape: {report['rows']:,} rows x {report['columns']} columns
- Missing required columns: {len(report['missing_columns'])}
- Unexpected columns: {len(report['unexpected_columns'])}
- Type violations: {len(report['type_violations'])}
- Exact duplicate rows observed: {report['exact_duplicate_rows_in_full_raw_data']}

## Range checks

{range_lines}

## Missing values

{missing_lines}

OpenML converts the Adult dataset's original `?` markers to missing values. The validation step reports them without changing or removing rows. The fitted categorical pipeline handles both literal `?` values and missing values.

## Row handling

The validation stage did not modify or silently drop any row. Cleaning occurs only after the stratified split. Exact duplicates are removed from the training partition only, while the test partition remains untouched.
"""
    path.write_text(content, encoding="utf-8")


def ingest(config: dict[str, Any]) -> pd.DataFrame:
    """Read the OpenML frame and return it without cleaning or filtering."""
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    dataset_config = config["dataset"]
    dataset = fetch_openml(
        name=dataset_config["name"],
        version=dataset_config["version"],
        as_frame=True,
        parser="auto",
    )
    raw_frame = dataset.frame
    if raw_frame is None:
        raise RuntimeError("OpenML did not return a pandas DataFrame.")
    return raw_frame


def validate_raw_data(
    raw_frame: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate the untouched frame, then return a renamed working copy."""
    dataset_config = config["dataset"]
    schema = config["schema"]
    source_target = dataset_config["source_target"]
    target = dataset_config["target"]

    expected_columns = schema["numeric_columns"] + schema["categorical_columns"] + [source_target]
    missing_columns = sorted(set(expected_columns) - set(raw_frame.columns))
    unexpected_columns = sorted(set(raw_frame.columns) - set(expected_columns))

    type_violations: dict[str, str] = {}
    for column in schema["numeric_columns"]:
        if column in raw_frame and not pd.api.types.is_integer_dtype(raw_frame[column]):
            type_violations[column] = str(raw_frame[column].dtype)
    for column in schema["categorical_columns"] + [source_target]:
        if column in raw_frame and not (
            isinstance(raw_frame[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(raw_frame[column])
            or pd.api.types.is_string_dtype(raw_frame[column])
        ):
            type_violations[column] = str(raw_frame[column].dtype)

    range_violations: dict[str, dict[str, Any]] = {}
    for column, limits in schema["ranges"].items():
        lower, upper = limits
        values = pd.to_numeric(raw_frame[column], errors="coerce")
        invalid = values.notna() & ~values.between(lower, upper, inclusive="both")
        range_violations[column] = {
            "allowed": [lower, upper],
            "count": int(invalid.sum()),
            "observed_min": int(values.min()),
            "observed_max": int(values.max()),
        }

    categorical_columns = schema["categorical_columns"] + [source_target]
    question_mark_counts = {
        column: int(raw_frame[column].astype("string").str.strip().eq("?").fillna(False).sum())
        for column in categorical_columns
    }
    missing_value_counts = {
        column: int(count)
        for column, count in raw_frame.isna().sum().items()
        if count
    }

    report = {
        "status": "pass"
        if not missing_columns
        and not unexpected_columns
        and not type_violations
        and not any(item["count"] for item in range_violations.values())
        else "fail",
        "rows": int(raw_frame.shape[0]),
        "columns": int(raw_frame.shape[1]),
        "expected_rows": dataset_config["expected_rows"],
        "expected_columns": dataset_config["expected_columns"],
        "missing_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "type_violations": type_violations,
        "range_violations": range_violations,
        "missing_value_counts": missing_value_counts,
        "literal_question_mark_counts": question_mark_counts,
        "exact_duplicate_rows_in_full_raw_data": int(raw_frame.duplicated().sum()),
        "notes": [
            "Validation did not remove or modify any row.",
            "OpenML represents Adult '?' tokens as missing values in the returned frame; both forms are handled by the fitted preprocessing pipeline.",
        ],
    }

    if raw_frame.shape != (
        dataset_config["expected_rows"],
        dataset_config["expected_columns"],
    ):
        report["status"] = "fail"
        report["shape_violation"] = True

    working_frame = raw_frame.copy(deep=True).rename(columns={source_target: target})
    return working_frame, report


def add_derived_features(frame: pd.DataFrame) -> pd.DataFrame:
    derived = frame.copy()
    derived["capital_net"] = derived["capital-gain"] - derived["capital-loss"]
    derived["hours_per_age"] = derived["hours-per-week"] / (derived["age"] - 16)
    return derived


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    config: dict[str, Any],
) -> ColumnTransformer:
    lower, upper = config["preprocessing"]["clip_quantiles"]
    numeric_pipeline = Pipeline(
        steps=[
            ("clip", QuantileClipper(lower=lower, upper=upper)),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("normalize_missing", MissingTokenNormalizer(config["preprocessing"]["missing_token"])),
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )


def remove_train_duplicates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_name: str,
) -> tuple[pd.DataFrame, pd.Series, int]:
    combined = X_train.copy()
    combined[target_name] = y_train
    duplicate_mask = combined.duplicated(keep="first")
    cleaned = combined.loc[~duplicate_mask]
    return (
        cleaned.drop(columns=[target_name]),
        cleaned[target_name],
        int(duplicate_mask.sum()),
    )


def fit_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    numeric_columns: list[str],
    categorical_columns: list[str],
    config: dict[str, Any],
) -> tuple[ColumnTransformer, LogisticRegression, dict[str, Any], Any, Any]:
    preprocessor = build_preprocessor(numeric_columns, categorical_columns, config)
    transformed_train = preprocessor.fit_transform(X_train)
    transformed_test = preprocessor.transform(X_test)

    model_config = config["model"]
    model = LogisticRegression(
        solver=model_config["solver"],
        max_iter=model_config["max_iter"],
        random_state=config["random_seed"],
    )
    model.fit(transformed_train, y_train)
    predictions = model.predict(transformed_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1": float(f1_score(y_test, predictions)),
        "transformed_features": int(transformed_train.shape[1]),
    }
    return preprocessor, model, metrics, transformed_train, transformed_test


def update_hash(hasher: Any, matrix: Any, label: str) -> None:
    hasher.update(label.encode("utf-8"))
    if sparse.issparse(matrix):
        canonical = matrix.tocsr(copy=True)
        canonical.sort_indices()
        hasher.update(np.asarray(canonical.shape, dtype=np.int64).tobytes())
        hasher.update(canonical.data.astype(np.float64, copy=False).tobytes())
        hasher.update(canonical.indices.astype(np.int64, copy=False).tobytes())
        hasher.update(canonical.indptr.astype(np.int64, copy=False).tobytes())
    else:
        values = np.ascontiguousarray(matrix)
        hasher.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        hasher.update(values.tobytes())


def hash_processed_dataset(
    transformed_train: Any,
    transformed_test: Any,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> str:
    hasher = hashlib.sha256()
    update_hash(hasher, transformed_train, "X_train")
    update_hash(hasher, transformed_test, "X_test")
    update_hash(hasher, np.asarray(y_train, dtype=np.int8), "y_train")
    update_hash(hasher, np.asarray(y_test, dtype=np.int8), "y_test")
    return hasher.hexdigest()


def label_quality_audit(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target: str,
    config: dict[str, Any],
    results_directory: Path,
) -> dict[str, Any]:
    grouped = frame.groupby(feature_columns, dropna=False, observed=True)[target].agg(["size", "nunique"])
    conflict_groups = grouped[grouped["nunique"] > 1]

    conflict_keys = conflict_groups.reset_index()[feature_columns]
    if conflict_keys.empty:
        conflict_rows = frame.iloc[0:0].copy()
    else:
        conflict_rows = frame.merge(conflict_keys, on=feature_columns, how="inner")
    conflict_rows.to_csv(results_directory / "duplicate_conflicts.csv", index=False)

    sample = frame.sample(
        n=config["label_quality"]["sample_size"],
        random_state=config["random_seed"],
    ).copy()
    impossible = pd.Series(False, index=sample.index)
    ranges = {
        **config["schema"]["ranges"],
        "education-num": [1, 16],
    }
    for column, (lower, upper) in ranges.items():
        values = pd.to_numeric(sample[column], errors="coerce")
        impossible |= values.notna() & ~values.between(lower, upper, inclusive="both")
    sample["impossible_value_flag"] = impossible
    sample.to_csv(results_directory / "manual_recheck_50.csv", index=False)

    return {
        "sample_size": int(len(sample)),
        "sample_impossible_value_count": int(impossible.sum()),
        "duplicate_feature_groups": int((grouped["size"] > 1).sum()),
        "conflicting_duplicate_groups": int(len(conflict_groups)),
        "rows_in_conflicting_groups": int(conflict_groups["size"].sum()),
        "method": "Grouped all 14 feature columns and counted groups containing more than one distinct income label.",
        "manual_review_file": "manual_recheck_50.csv",
        "manual_review_fields": [
            "age",
            "education-num",
            "capital-gain",
            "capital-loss",
            "hours-per-week",
            "categorical values and missing markers",
        ],
    }


def write_data_card(
    path: Path,
    validation: dict[str, Any],
    label_quality: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    processed_hash: str,
) -> None:
    missing = validation["missing_value_counts"]
    content = f"""# Data Card: UCI Adult

## Dataset overview

The dataset contains {validation['rows']:,} rows, 14 input features, and one binary income label. The task is to predict whether annual income is greater than USD 50,000. The data was extracted from the 1994 United States Census database and is distributed through the UCI Machine Learning Repository and OpenML.

## Source and license

- UCI Adult dataset: https://archive.ics.uci.edu/dataset/2/adult
- DOI: https://doi.org/10.24432/C5XW20
- OpenML loader: `fetch_openml(name='adult', version=2, as_frame=True)`
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)

## Schema and missing values

The inputs contain six integer features and eight categorical features. OpenML exposes the original question-mark missing markers as missing values. The raw missing counts were `{json.dumps(missing, sort_keys=True)}`. Validation reports these values and does not remove rows.

## Processing

The data is split 70/30 with stratification before any cleaning. Exact duplicates are removed only from the training partition. Numeric values are clipped to the training partition's 1st and 99th percentiles and then median-imputed. Categorical values are mode-imputed and one-hot encoded. All learned preprocessing is fitted on training data only. The derived-feature variant adds `capital_net` and `hours_per_age`.

## Baseline results

- Without derived features: accuracy {metrics['without_derived_features']['accuracy']:.4f}, F1 {metrics['without_derived_features']['f1']:.4f}
- With derived features: accuracy {metrics['with_derived_features']['accuracy']:.4f}, F1 {metrics['with_derived_features']['f1']:.4f}

## Label quality

The duplicate-conflict audit found {label_quality['conflicting_duplicate_groups']} duplicate feature groups with conflicting labels, covering {label_quality['rows_in_conflicting_groups']} rows. A seeded sample of 50 rows is stored for manual comparison with the data dictionary. The range-based review found {label_quality['sample_impossible_value_count']} impossible values in that sample.

## Known biases and limitations

The data reflects the United States in 1994 and should not be treated as representative of current populations or labor markets. The target is imbalanced toward `<=50K`. Features such as race, sex, relationship, and marital status can encode historical and structural discrimination. The USD 50,000 threshold and the available features are an incomplete representation of socioeconomic status. Accuracy and F1 do not establish fairness across demographic groups.

## Privacy concerns

The released records omit direct names, but combinations of demographic, employment, age, and location-related attributes can act as quasi-identifiers. The data should not be used to make high-stakes decisions about individuals. Derived or exported data should retain access controls and avoid attempts at re-identification.

## Reproducibility and integrity

- Random seed: 42
- Configuration: `lab04/config.yaml`
- Fitted transformer: `lab04/results/preprocessor.joblib`
- Processed-data SHA256: `{processed_hash}`
- One-command run: `python lab04/src/run_pipeline.py --config lab04/config.yaml`
"""
    path.write_text(content, encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results_directory = resolve_path(config["paths"]["results_directory"])
    data_directory = resolve_path(config["paths"]["data_directory"])
    results_directory.mkdir(parents=True, exist_ok=True)
    data_directory.mkdir(parents=True, exist_ok=True)

    raw_frame = ingest(config)
    ingestion_report = {
        "rows": int(raw_frame.shape[0]),
        "columns": int(raw_frame.shape[1]),
        "source": "OpenML adult version 2",
        "modified_during_ingestion": False,
    }
    write_json(results_directory / "ingestion_report.json", ingestion_report)

    frame, validation_report = validate_raw_data(raw_frame, config)
    write_json(results_directory / "validation_report.json", validation_report)
    write_validation_markdown(results_directory / "validation_report.md", validation_report)
    if validation_report["status"] != "pass":
        raise ValueError("Raw-data validation failed. See validation_report.json.")

    target = config["dataset"]["target"]
    feature_columns = [column for column in frame.columns if column != target]
    X = frame[feature_columns]
    y = frame[target]
    X_train, X_test, y_train_labels, y_test_labels = train_test_split(
        X,
        y,
        test_size=config["split"]["test_size"],
        random_state=config["random_seed"],
        stratify=y,
    )
    X_train, y_train_labels, duplicates_removed = remove_train_duplicates(
        X_train,
        y_train_labels,
        target,
    )
    y_train = (y_train_labels.astype("string") == ">50K").to_numpy(dtype=np.int8)
    y_test = (y_test_labels.astype("string") == ">50K").to_numpy(dtype=np.int8)

    numeric_columns = list(config["schema"]["numeric_columns"])
    categorical_columns = list(config["schema"]["categorical_columns"])

    base_preprocessor, _, base_metrics, _, _ = fit_and_evaluate(
        X_train,
        X_test,
        y_train,
        y_test,
        numeric_columns,
        categorical_columns,
        config,
    )
    del base_preprocessor

    X_train_derived = add_derived_features(X_train)
    X_test_derived = add_derived_features(X_test)
    derived_numeric_columns = numeric_columns + list(config["derived_features"])
    preprocessor, model, derived_metrics, transformed_train, transformed_test = fit_and_evaluate(
        X_train_derived,
        X_test_derived,
        y_train,
        y_test,
        derived_numeric_columns,
        categorical_columns,
        config,
    )

    joblib.dump(preprocessor, resolve_path(config["paths"]["preprocessor"]))
    joblib.dump(model, results_directory / "logistic_regression.joblib")

    comparison = pd.DataFrame(
        [
            {"variant": "without_derived_features", **base_metrics},
            {"variant": "with_derived_features", **derived_metrics},
        ]
    )
    comparison.to_csv(results_directory / "baseline_comparison.csv", index=False)

    if sparse.issparse(transformed_train):
        sparse.save_npz(data_directory / "processed_train.npz", transformed_train.tocsr())
        sparse.save_npz(data_directory / "processed_test.npz", transformed_test.tocsr())
    else:
        np.save(data_directory / "processed_train.npy", transformed_train)
        np.save(data_directory / "processed_test.npy", transformed_test)
    np.save(data_directory / "train_labels.npy", y_train)
    np.save(data_directory / "test_labels.npy", y_test)

    processed_hash = hash_processed_dataset(
        transformed_train,
        transformed_test,
        y_train,
        y_test,
    )
    (results_directory / "processed_dataset.sha256").write_text(
        processed_hash + "  canonical_processed_train_test\n",
        encoding="utf-8",
    )

    label_quality = label_quality_audit(
        frame,
        feature_columns,
        target,
        config,
        results_directory,
    )
    write_json(results_directory / "label_quality_report.json", label_quality)

    run_summary = {
        "random_seed": config["random_seed"],
        "raw_rows": int(len(frame)),
        "train_rows_before_duplicate_removal": int(len(X_train) + duplicates_removed),
        "train_duplicates_removed": duplicates_removed,
        "train_rows_after_duplicate_removal": int(len(X_train)),
        "test_rows_untouched": int(len(X_test)),
        "metrics": {
            "without_derived_features": base_metrics,
            "with_derived_features": derived_metrics,
        },
        "processed_sha256": processed_hash,
    }
    write_json(results_directory / "run_summary.json", run_summary)

    write_data_card(
        REPOSITORY_ROOT / "lab04" / "data_card.md",
        validation_report,
        label_quality,
        run_summary["metrics"],
        processed_hash,
    )

    print(json.dumps(run_summary, indent=2))
    print(f"Saved evidence to {results_directory}")


if __name__ == "__main__":
    main()
