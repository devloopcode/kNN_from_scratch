"""Tests for KNNRegressor (Step 5)."""

import numpy as np
import pytest

from knn.estimators import KNNRegressor

X = np.array([[1.0], [2.0], [10.0]])
y = np.array([10.0, 40.0, 100.0])


def test_uniform_prediction_is_the_mean_of_the_neighbors() -> None:
    """Protects the plain average."""
    np.testing.assert_allclose(KNNRegressor(n_neighbors=2).fit(X, y).predict([[0.0]]), [25])


def test_distance_prediction_is_a_weighted_mean() -> None:
    """Protects the weights: (10 * 1 + 40 * 0.5) / 1.5 = 20."""
    np.testing.assert_allclose(KNNRegressor(n_neighbors=2, weights="distance").fit(X, y).predict([[0.0]]), [20])


def test_exact_match_returns_its_own_target() -> None:
    """Protects against dividing by zero."""
    np.testing.assert_allclose(KNNRegressor(n_neighbors=3, weights="distance").fit(X, y).predict([[2.0]]), [40])


@pytest.mark.parametrize(("bad_y", "message"), [(["a", "b", "c"], "numbers"), ([1.0, np.nan, 2.0], "NaN")])
def test_bad_targets_are_refused(bad_y, message) -> None:
    """Protects against averaging labels or missing values."""
    with pytest.raises(ValueError, match=message):
        KNNRegressor(n_neighbors=1).fit(X, bad_y)
