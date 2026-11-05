"""Reusable, joblib-safe transformers for the Lab 4 data pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric columns to quantiles learned only from training data."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99) -> None:
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        values = check_array(X, dtype=float, force_all_finite="allow-nan")
        self.lower_bounds_ = np.nanquantile(values, self.lower, axis=0)
        self.upper_bounds_ = np.nanquantile(values, self.upper, axis=0)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, ["lower_bounds_", "upper_bounds_"])
        values = check_array(X, dtype=float, force_all_finite="allow-nan")
        return np.clip(values, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)

class MissingTokenNormalizer(BaseEstimator, TransformerMixin):
    """Convert literal question marks and pandas missing values to np.nan."""

    def __init__(self, token: str = "?") -> None:
        self.token = token

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).astype(object)

        def normalize(value):
            if pd.isna(value):
                return np.nan
            if isinstance(value, str) and value.strip() == self.token:
                return np.nan
            return value

        return frame.map(normalize).to_numpy(dtype=object)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)
