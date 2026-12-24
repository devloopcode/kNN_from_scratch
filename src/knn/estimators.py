"""KNNClassifier and KNNRegressor (Steps 3 to 5).

scikit-learn gives only the base classes and the "is fitted" check. All kNN logic is ours.
"""

from numbers import Integral
from typing import Self

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from knn.neighbors import DEFAULT_CHUNK_SIZE, DISTANCE_FUNCTIONS, find_neighbors

WEIGHT_OPTIONS: tuple[str, ...] = ("uniform", "distance")


def _check_features(X: np.ndarray) -> np.ndarray:
    """Return X as a new float64 array (n_samples, n_features), or explain what is wrong."""
    try:
        X = np.array(X, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("X must contain only numbers. Encode or drop text columns first.") from error
    if X.ndim != 2:
        raise ValueError(f"X must be 2D (n_samples, n_features), got {X.ndim}D. For one sample use X.reshape(1, -1).")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"X is empty, with shape {X.shape}. Give at least one row and one feature.")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinite values. Remove or fill them first.")
    return X


def _check_target(y: np.ndarray, n_samples: int) -> np.ndarray:
    """Return y as a new array (n_samples,), or explain what is wrong."""
    y = np.array(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1D, got shape {y.shape}. Use y.ravel() if it has one column.")
    if len(y) != n_samples:
        raise ValueError(f"X has {n_samples} rows but y has {len(y)}. They must match.")
    return y


def neighbor_weights(distances: np.ndarray, weights: str) -> np.ndarray:
    """Turn sorted neighbor distances (n_query, k) into voting weights (n_query, k).

    "uniform": every neighbor counts 1.
    "distance": closer neighbors count more (1 / distance, scaled so the nearest counts 1).
    If any neighbor is at distance 0, only the neighbors at distance 0 count.
    """
    if weights == "uniform":
        return np.ones_like(distances)
    nearest = distances[:, :1]  # (n_query, 1)
    is_exact = distances == 0
    # Where the distance is 0 we divide by 1 instead; those rows are replaced just below.
    scaled = nearest / np.where(is_exact, 1, distances)
    return np.where(nearest == 0, is_exact.astype(np.float64), scaled)


class _KNNBase(BaseEstimator):
    """What the classifier and the regressor share: parameters, checks and neighbor search."""

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        metric: str = "euclidean",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.chunk_size = chunk_size

    def _check_params(self, n_samples: int) -> None:
        for name in ("n_neighbors", "chunk_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}.")
        if self.n_neighbors > n_samples:
            raise ValueError(f"n_neighbors={self.n_neighbors} is more than the {n_samples} training rows. Use a smaller k.")
        if self.weights not in WEIGHT_OPTIONS:
            raise ValueError(f"weights must be one of {WEIGHT_OPTIONS}, got {self.weights!r}.")
        if self.metric not in DISTANCE_FUNCTIONS:
            raise ValueError(f"metric must be one of {sorted(DISTANCE_FUNCTIONS)}, got {self.metric!r}.")

    def _store_features(self, X: np.ndarray) -> None:
        """Check X (n_samples, n_features) and the parameters, then keep a copy of X."""
        X = _check_features(X)
        self._check_params(len(X))
        self.X_ = X
        self.n_features_in_ = X.shape[1]

    def kneighbors(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Distances and training rows of the neighbors, each (n_samples, n_neighbors), nearest first."""
        check_is_fitted(self)
        X = _check_features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, but fit saw {self.n_features_in_}. Use the same columns.")
        self._check_params(len(self.X_))
        return find_neighbors(X, self.X_, self.n_neighbors, self.metric, self.chunk_size)


class KNNClassifier(ClassifierMixin, _KNNBase):
    """Predict the class with the most (weighted) votes among the k nearest neighbors."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Store the training data. X: (n_samples, n_features), y: (n_samples,)."""
        self._store_features(X)
        y = _check_target(y, len(self.X_))
        # classes_ is sorted; y_encoded_ holds the position of each label in classes_.
        self.classes_, self.y_encoded_ = np.unique(y, return_inverse=True)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Share of the votes for each class: (n_samples, n_classes), in the order of classes_."""
        distances, indices = self.kneighbors(X)
        weights = neighbor_weights(distances, self.weights)
        neighbor_classes = self.y_encoded_[indices]  # (n_samples, k)
        votes = np.zeros((len(indices), len(self.classes_)))
        rows = np.arange(len(indices))[:, np.newaxis]
        np.add.at(votes, (rows, neighbor_classes), weights)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted labels (n_samples,). On a tie, the smallest class in sorted order wins."""
        probabilities = self.predict_proba(X)  # first, because it checks that the model is fitted
        # argmax returns the first maximum, and classes_ is sorted.
        return self.classes_[np.argmax(probabilities, axis=1)]


class KNNRegressor(RegressorMixin, _KNNBase):
    """Predict the (weighted) mean target of the k nearest neighbors."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Store the training data. X: (n_samples, n_features), y: (n_samples,) of numbers."""
        self._store_features(X)
        y = _check_target(y, len(self.X_))
        try:
            y = y.astype(np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("y must contain numbers for regression. For labels use KNNClassifier.") from error
        if not np.isfinite(y).all():
            raise ValueError("y contains NaN or infinite values. Remove those rows first.")
        self.y_ = y
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted values (n_samples,)."""
        distances, indices = self.kneighbors(X)
        weights = neighbor_weights(distances, self.weights)
        return np.sum(weights * self.y_[indices], axis=1) / np.sum(weights, axis=1)
