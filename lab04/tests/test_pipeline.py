from __future__ import annotations

import numpy as np
import pandas as pd

from lab04.src.pipeline_components import MissingTokenNormalizer, QuantileClipper
from lab04.src.run_pipeline import add_derived_features, hash_processed_dataset


def test_quantile_clipper_uses_fitted_bounds() -> None:
    train = np.array([[0.0], [1.0], [2.0], [100.0]])
    clipper = QuantileClipper(lower=0.0, upper=0.75).fit(train)
    transformed = clipper.transform(np.array([[-50.0], [200.0]]))
    assert transformed[0, 0] == 0.0
    assert transformed[1, 0] == clipper.upper_bounds_[0]


def test_missing_token_normalizer_handles_question_mark_and_nan() -> None:
    values = pd.DataFrame({"a": ["Private", "?", np.nan]})
    transformed = MissingTokenNormalizer("?").fit_transform(values)
    assert transformed[0, 0] == "Private"
    assert np.isnan(transformed[1, 0])
    assert np.isnan(transformed[2, 0])


def test_derived_features_match_required_formulas() -> None:
    frame = pd.DataFrame(
        {
            "capital-gain": [100],
            "capital-loss": [25],
            "hours-per-week": [40],
            "age": [36],
        }
    )
    derived = add_derived_features(frame)
    assert derived.loc[0, "capital_net"] == 75
    assert derived.loc[0, "hours_per_age"] == 2.0


def test_processed_hash_is_deterministic_and_content_sensitive() -> None:
    X_train = np.array([[1.0, 2.0]])
    X_test = np.array([[3.0, 4.0]])
    y_train = np.array([0], dtype=np.int8)
    y_test = np.array([1], dtype=np.int8)
    first = hash_processed_dataset(X_train, X_test, y_train, y_test)
    second = hash_processed_dataset(X_train, X_test, y_train, y_test)
    changed = hash_processed_dataset(X_train, X_test + 1, y_train, y_test)
    assert first == second
    assert first != changed
