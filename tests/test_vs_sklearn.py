"""Comparison with scikit-learn (Steps 4 and 5)."""

import numpy as np
import pytest
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from knn.config import RANDOM_SEED
from knn.estimators import KNNClassifier, KNNRegressor
from knn.scaler import SimpleStandardScaler

SETTINGS = [
    {"n_neighbors": k, "weights": weights, "metric": metric}
    for k in (1, 4, 15) for weights in ("uniform", "distance") for metric in ("euclidean", "manhattan")
]


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """300 training rows, 3 classes, and 100 new rows; 20 of the new rows are copies of training rows."""
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.normal(size=(300, 5))
    y = np.digitize(X[:, 0] + rng.normal(scale=0.5, size=300), [-0.5, 0.5])
    return X, y, np.vstack([rng.normal(size=(80, 5)), X[:20]])


@pytest.mark.parametrize("params", SETTINGS)
def test_classifier_agrees(data, params) -> None:
    """Protects distances, labels and probabilities against an independent implementation."""
    X, y, X_new = data
    labels = np.array(["low", "mid", "high"])[y]
    ours = KNNClassifier(**params).fit(X, labels)
    theirs = KNeighborsClassifier(algorithm="brute", **params).fit(X, labels)
    np.testing.assert_allclose(ours.kneighbors(X_new)[0], theirs.kneighbors(X_new)[0], atol=1e-7)
    np.testing.assert_array_equal(ours.predict(X_new[:80]), theirs.predict(X_new[:80]))
    np.testing.assert_allclose(ours.predict_proba(X_new[:80]), theirs.predict_proba(X_new[:80]), atol=1e-7)


@pytest.mark.parametrize("params", SETTINGS)
def test_regressor_agrees(data, params) -> None:
    """Protects the regressor in the same way."""
    X, _, X_new = data
    target = X @ np.arange(1, 6)
    ours = KNNRegressor(**params).fit(X, target).predict(X_new[:80])
    theirs = KNeighborsRegressor(algorithm="brute", **params).fit(X, target).predict(X_new[:80])
    np.testing.assert_allclose(ours, theirs, atol=1e-7)


def test_exact_copies_agree_with_the_tree_search(data) -> None:
    """Protects distance weights on duplicates; the tree also measures exactly 0 for a copy."""
    X, y, X_new = data
    ours = KNNClassifier(weights="distance").fit(X, y)
    theirs = KNeighborsClassifier(weights="distance", algorithm="kd_tree").fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(X_new[80:]), theirs.predict_proba(X_new[80:]))


def test_works_in_a_pipeline_with_cross_validation(data) -> None:
    """Protects compatibility with the scikit-learn tools used in Part B."""
    X, y, _ = data
    ours = cross_val_score(make_pipeline(StandardScaler(), KNNClassifier()), X, y, cv=5)
    theirs = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier()), X, y, cv=5)
    np.testing.assert_allclose(ours, theirs)


def test_simple_scaler_agrees(data) -> None:
    """Protects our scaler, including a constant column."""
    X = np.column_stack([data[0], np.full(300, 7.0)])
    np.testing.assert_allclose(SimpleStandardScaler().fit_transform(X), StandardScaler().fit_transform(X), atol=1e-12)
