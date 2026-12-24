"""Search for the k nearest neighbors, NumPy only (Steps 3 and 5)."""

import numpy as np

from knn.distances import euclidean_fast, manhattan

DISTANCE_FUNCTIONS = {"euclidean": euclidean_fast, "manhattan": manhattan}
DEFAULT_CHUNK_SIZE: int = 256


def chosen_distances(X_query: np.ndarray, X_train: np.ndarray, indices: np.ndarray, metric: str) -> np.ndarray:
    """Recompute only the chosen distances, directly from the differences.

    X_query: (n_query, n_features), X_train: (n_train, n_features), indices: (n_query, k).
    Returns (n_query, k). Identical points give exactly 0, unlike the fast formula.
    """
    diff = X_query[:, np.newaxis, :] - X_train[indices]  # (n_query, k, n_features)
    if metric == "euclidean":
        return np.sqrt(np.sum(diff**2, axis=2))
    return np.sum(np.abs(diff), axis=2)


def _find_in_chunk(X_query: np.ndarray, X_train: np.ndarray, k: int, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Find the neighbors of one block of queries. Returns two (n_query, k) arrays."""
    all_distances = DISTANCE_FUNCTIONS[metric](X_query, X_train)  # (n_query, n_train)
    # argpartition puts the k smallest first, but NOT in order. It is cheaper than a full sort.
    indices = np.argpartition(all_distances, k - 1, axis=1)[:, :k]
    distances = chosen_distances(X_query, X_train, indices, metric)
    # Sort the k by distance; equal distances are ordered by training row.
    order = np.lexsort((indices, distances), axis=1)
    return np.take_along_axis(distances, order, axis=1), np.take_along_axis(indices, order, axis=1)


def find_neighbors(
    X_query: np.ndarray,
    X_train: np.ndarray,
    k: int,
    metric: str = "euclidean",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the distances and training rows of the k nearest neighbors, nearest first.

    X_query: (n_query, n_features), X_train: (n_train, n_features).
    Returns distances (n_query, k) and indices (n_query, k).
    Queries are handled chunk_size at a time, so memory does not grow with n_query x n_train.
    If several points tie for position k, which of them is kept is arbitrary.
    """
    if metric not in DISTANCE_FUNCTIONS:
        raise ValueError(f"metric must be one of {sorted(DISTANCE_FUNCTIONS)}, got {metric!r}.")
    if not 1 <= k <= len(X_train):
        raise ValueError(f"k must be between 1 and the number of training rows ({len(X_train)}), got {k}.")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}.")

    X_query = np.array(X_query, dtype=np.float64)
    X_train = np.array(X_train, dtype=np.float64)
    distances = np.empty((len(X_query), k))
    indices = np.empty((len(X_query), k), dtype=np.intp)
    for start in range(0, len(X_query), chunk_size):
        block = slice(start, start + chunk_size)
        distances[block], indices[block] = _find_in_chunk(X_query[block], X_train, k, metric)
    return distances, indices
