"""Tests for distances.py (Step 2)."""

import numpy as np
import pytest

from knn.config import RANDOM_SEED
from knn.distances import euclidean_broadcast, euclidean_fast, euclidean_loops, manhattan

EUCLIDEAN_FUNCTIONS = [euclidean_loops, euclidean_broadcast, euclidean_fast]
ALL_FUNCTIONS = [*EUCLIDEAN_FUNCTIONS, manhattan]

# Small enough to check on paper. 2 rows against 3 rows, so swapped axes are visible.
A = np.array([[0, 0], [3, 3]])
B = np.array([[3, 4], [3, 1], [0, 0]])


@pytest.mark.parametrize("distance", EUCLIDEAN_FUNCTIONS)
def test_euclidean_matches_hand_calculation(distance) -> None:
    """Protects against a wrong formula or swapped rows and columns."""
    expected = np.array([[5, np.sqrt(10), 0], [1, 2, np.sqrt(18)]])
    np.testing.assert_allclose(distance(A, B), expected, atol=1e-12)


def test_manhattan_matches_hand_calculation() -> None:
    """Protects against a wrong formula or a missing absolute value."""
    np.testing.assert_allclose(manhattan(A, B), [[7, 4, 0], [1, 2, 6]])


@pytest.mark.parametrize("distance", [euclidean_broadcast, euclidean_fast])
def test_quick_versions_match_loops(distance) -> None:
    """Protects against a quick version that is only right on the tiny example."""
    rng = np.random.default_rng(RANDOM_SEED)
    X, Y = rng.normal(size=(20, 5)), rng.normal(size=(30, 5))
    np.testing.assert_allclose(distance(X, Y), euclidean_loops(X, Y), atol=1e-10)


def test_fast_version_never_gives_nan() -> None:
    """Protects against the square root of a tiny negative number caused by rounding."""
    X = np.random.default_rng(RANDOM_SEED).normal(size=(50, 5))
    assert np.isfinite(euclidean_fast(X, X)).all()


@pytest.mark.parametrize(("distance", "expected"), [
    (euclidean_loops, 250), (euclidean_broadcast, 250), (euclidean_fast, 250), (manhattan, 350),
])
def test_small_integer_types_do_not_wrap_around(distance, expected) -> None:
    """Protects against uint8 math, where 0 - 150 gives 106 instead of -150."""
    a = np.array([[0, 0]], dtype=np.uint8)
    b = np.array([[150, 200]], dtype=np.uint8)
    np.testing.assert_allclose(distance(a, b), [[expected]])


@pytest.mark.parametrize("distance", ALL_FUNCTIONS)
def test_inputs_are_not_modified(distance) -> None:
    """Protects the caller's arrays from being changed."""
    a, b = A.astype(float), B.astype(float)
    a_before, b_before = a.copy(), b.copy()
    distance(a, b)
    np.testing.assert_array_equal(a, a_before)
    np.testing.assert_array_equal(b, b_before)
