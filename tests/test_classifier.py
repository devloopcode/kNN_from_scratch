"""Tests for KNNClassifier (Steps 3 to 5)."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from knn.config import RANDOM_SEED
from knn.estimators import KNNClassifier, neighbor_weights

X = np.array([[1, 1], [3, 1], [1, 2], [4, 3], [6, 3], [6, 7]])
y = np.array(["A", "A", "A", "B", "B", "B"])
X_NEW = np.array([[3, 3]])


@pytest.mark.parametrize(("k", "expected"), [(1, "B"), (3, "A"), (5, "A")])
def test_prediction_matches_step_1_by_hand(k, expected) -> None:
    """Protects the whole path from distances to votes, with string labels."""
    assert KNNClassifier(n_neighbors=k).fit(X, y).predict(X_NEW)[0] == expected


def test_probabilities_are_vote_shares() -> None:
    """Protects the class order and the sum of the probabilities."""
    model = KNNClassifier(n_neighbors=3).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X_NEW), [[2 / 3, 1 / 3]])


def test_vote_tie_goes_to_the_smallest_class() -> None:
    """Protects against a tie being decided by row order."""
    model = KNNClassifier(n_neighbors=2).fit([[1.0], [-1.0]], ["z", "a"])
    assert model.predict([[0.0]])[0] == "a"


def test_k_1_is_perfect_on_its_own_training_data() -> None:
    """Shows a known trap: even random labels are "learned" perfectly when k=1."""
    rng = np.random.default_rng(RANDOM_SEED)
    X_random, y_random = rng.normal(size=(60, 3)), rng.integers(0, 3, size=60)
    assert KNNClassifier(n_neighbors=1).fit(X_random, y_random).score(X_random, y_random) == 1.0


def test_distance_weights_by_hand() -> None:
    """Protects 1/distance weighting: 1 near vote beats 2 far ones."""
    model = KNNClassifier(n_neighbors=3, weights="distance").fit([[1.0], [4.0], [-4.0]], ["B", "A", "A"])
    np.testing.assert_allclose(model.predict_proba([[0.0]]), [[1 / 3, 2 / 3]])


def test_only_exact_matches_vote_when_there_is_one() -> None:
    """Protects against dividing by zero, and against far points still voting."""
    np.testing.assert_array_equal(neighbor_weights(np.array([[0.0, 0.0, 2.0]]), "distance"), [[1, 1, 0]])


def test_tiny_distances_do_not_overflow() -> None:
    """Protects against 1/distance becoming infinite."""
    weights = neighbor_weights(np.array([[1e-320, 1.0]]), "distance")
    assert np.isfinite(weights).all()


@pytest.mark.parametrize(("params", "message"), [
    ({"n_neighbors": 0}, "n_neighbors"), ({"n_neighbors": 2.5}, "n_neighbors"), ({"n_neighbors": 7}, "smaller k"),
    ({"weights": "x"}, "weights"), ({"metric": "x"}, "metric"), ({"chunk_size": 0}, "chunk_size"),
])
def test_bad_parameters_are_refused(params, message) -> None:
    """Protects the user from a confusing error deep inside NumPy."""
    with pytest.raises(ValueError, match=message):
        KNNClassifier(**params).fit(X, y)


@pytest.mark.parametrize(("bad_X", "bad_y", "message"), [
    ([1, 2, 3], [0, 1, 0], "2D"), ([[1.0], [np.nan]], [0, 1], "NaN"), ([["a"], ["b"]], [0, 1], "numbers"),
    ([[1.0], [2.0]], [0], "match"), ([[1.0], [2.0]], [[0], [1]], "1D"), (np.empty((0, 2)), [], "empty"),
])
def test_bad_training_data_is_refused(bad_X, bad_y, message) -> None:
    """Protects against silently training on broken data."""
    with pytest.raises(ValueError, match=message):
        KNNClassifier(n_neighbors=1).fit(bad_X, bad_y)


def test_predict_checks() -> None:
    """Protects against predicting before fit, or with other columns."""
    with pytest.raises(NotFittedError):
        KNNClassifier().predict(X_NEW)
    with pytest.raises(ValueError, match="features"):
        KNNClassifier(n_neighbors=1).fit(X, y).predict([[1.0, 2.0, 3.0]])


def test_training_data_is_copied() -> None:
    """Protects the fitted model from later changes to the caller's array."""
    X_mine = X.astype(float)
    model = KNNClassifier(n_neighbors=3).fit(X_mine, y)
    X_mine[:] = 0
    np.testing.assert_array_equal(model.X_, X)


def test_clone_keeps_parameters() -> None:
    """Protects compatibility with GridSearchCV, which clones the model."""
    assert clone(KNNClassifier(n_neighbors=7, weights="distance")).get_params()["n_neighbors"] == 7
