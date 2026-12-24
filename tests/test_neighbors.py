"""Tests for neighbors.py (Step 3, chunks from Step 5)."""

import numpy as np
import pytest

from knn.config import RANDOM_SEED
from knn.distances import euclidean_loops, manhattan
from knn.neighbors import find_neighbors


def test_neighbors_match_hand_calculation() -> None:
    """Protects against wrong or unsorted neighbors, on the Step 1 example."""
    X = np.array([[1, 1], [3, 1], [1, 2], [4, 3], [6, 3], [6, 7]])
    distances, indices = find_neighbors(np.array([[3, 3]]), X, k=5)
    np.testing.assert_array_equal(indices, [[3, 1, 2, 0, 4]])
    np.testing.assert_allclose(distances, [[1, 2, np.sqrt(5), np.sqrt(8), 3]])


@pytest.mark.parametrize(("metric", "reference"), [("euclidean", euclidean_loops), ("manhattan", manhattan)])
def test_neighbors_match_a_full_sort(metric, reference) -> None:
    """Protects against argpartition keeping the wrong rows."""
    rng = np.random.default_rng(RANDOM_SEED)
    query, train = rng.normal(size=(40, 4)), rng.normal(size=(100, 4))
    distances, _ = find_neighbors(query, train, k=7, metric=metric)
    np.testing.assert_allclose(distances, np.sort(reference(query, train), axis=1)[:, :7])


def test_identical_points_are_at_exactly_zero() -> None:
    """Protects against the rounding of the fast formula."""
    X = np.random.default_rng(RANDOM_SEED).normal(size=(50, 16))
    distances, indices = find_neighbors(X, X, k=1)
    assert (distances == 0).all()
    np.testing.assert_array_equal(indices[:, 0], np.arange(50))


@pytest.mark.parametrize("chunk_size", [1, 7, 40, 1000])
def test_chunk_size_does_not_change_the_answer(chunk_size) -> None:
    """Protects against lost or repeated rows at the edges of a chunk."""
    rng = np.random.default_rng(RANDOM_SEED)
    query, train = rng.normal(size=(40, 4)), rng.normal(size=(100, 4))
    expected = find_neighbors(query, train, k=5, chunk_size=40)
    actual = find_neighbors(query, train, k=5, chunk_size=chunk_size)
    np.testing.assert_array_equal(actual[1], expected[1])
    np.testing.assert_allclose(actual[0], expected[0])


def test_k_can_equal_the_number_of_training_rows() -> None:
    """Protects against an off-by-one error at the largest k."""
    _, indices = find_neighbors(np.array([[0.0]]), np.array([[3.0], [1.0], [2.0]]), k=3)
    np.testing.assert_array_equal(indices, [[1, 2, 0]])
