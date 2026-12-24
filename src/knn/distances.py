"""Euclidean and Manhattan distances, NumPy only (Step 2).

Every function takes two tables of points and returns one table of distances:
    A: (n_a, n_features), B: (n_b, n_features) -> D: (n_a, n_b)
D[i, j] is the distance between row i of A and row j of B.
"""

import numpy as np


def euclidean_loops(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Euclidean distances with two Python loops: slow, but easy to trust.

    A: (n_a, n_features), B: (n_b, n_features). Returns D: (n_a, n_b).
    """
    A = np.array(A, dtype=np.float64)
    B = np.array(B, dtype=np.float64)
    n_a, n_b = A.shape[0], B.shape[0]
    D = np.empty((n_a, n_b))
    for i in range(n_a):
        for j in range(n_b):
            diff = A[i] - B[j]  # (n_features,)
            D[i, j] = np.sqrt(np.sum(diff**2))
    return D


def euclidean_broadcast(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Euclidean distances without loops, using a 3D array of differences.

    A: (n_a, n_features), B: (n_b, n_features). Returns D: (n_a, n_b).
    Memory: the differences have shape (n_a, n_b, n_features), which can be huge.
    """
    A = np.array(A, dtype=np.float64)
    B = np.array(B, dtype=np.float64)
    diff = A[:, np.newaxis, :] - B  # (n_a, 1, n_features) - (n_b, n_features) -> (n_a, n_b, n_features)
    return np.sqrt(np.sum(diff**2, axis=2))


def euclidean_fast(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Euclidean distances from |a - b|^2 = |a|^2 + |b|^2 - 2 * (a . b).

    A: (n_a, n_features), B: (n_b, n_features). Returns D: (n_a, n_b).
    Never builds a 3D array. Rounding can make near-zero distances slightly wrong.
    """
    A = np.array(A, dtype=np.float64)
    B = np.array(B, dtype=np.float64)
    a_squared = np.sum(A**2, axis=1)[:, np.newaxis]  # (n_a, 1)
    b_squared = np.sum(B**2, axis=1)  # (n_b,)
    dot_products = A @ B.T  # (n_a, n_b)
    squared = a_squared + b_squared - 2 * dot_products
    # Rounding can give a tiny negative number, and its square root would be NaN.
    return np.sqrt(np.maximum(squared, 0))


def manhattan(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Manhattan distances: the sum of the absolute differences.

    A: (n_a, n_features), B: (n_b, n_features). Returns D: (n_a, n_b).
    """
    A = np.array(A, dtype=np.float64)
    B = np.array(B, dtype=np.float64)
    D = np.zeros((A.shape[0], B.shape[0]))
    # One feature at a time: only 2D arrays, so no huge (n_a, n_b, n_features) array.
    for feature in range(A.shape[1]):
        D += np.abs(A[:, feature, np.newaxis] - B[:, feature])
    return D
