"""A small standard scaler, for learning (Step 10)."""

from typing import Self

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class SimpleStandardScaler(TransformerMixin, BaseEstimator):
    """Give every feature mean 0 and standard deviation 1, using the training rows only."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> Self:
        """Learn the mean and standard deviation of each column. X: (n_samples, n_features)."""
        X = np.array(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        # A constant column has std 0. Dividing by 1 leaves it at 0 instead of NaN.
        self.scale_ = np.where(std == 0, 1, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return a scaled copy of X: (n_samples, n_features)."""
        check_is_fitted(self)
        return (np.array(X, dtype=np.float64) - self.mean_) / self.scale_
