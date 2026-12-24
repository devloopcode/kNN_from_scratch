"""Plots, saved to figures/ (from Step 1)."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from knn.config import FIGURE_DPI

# Each class gets a color AND a shape, so color-blind readers can tell them apart.
CLASS_COLORS: tuple[str, ...] = ("#257de0", "#f47230", "#00b894")
CLASS_MARKERS: tuple[str, ...] = ("o", "s", "^")
INK: str = "#191919"
GRID_COLOR: str = "#e7e7e7"
LINE_COLOR: str = "#666666"


def plot_neighbors(
    X: np.ndarray,
    y: np.ndarray,
    x_new: np.ndarray,
    neighbor_rows: Sequence[int],
    save_path: Path,
) -> Figure:
    """Plot 2D points, one new point, and lines to its neighbors.

    X: (n_points, 2), y: (n_points,), x_new: (2,).
    neighbor_rows: row numbers in X of the chosen neighbors.
    """
    classes = np.unique(y)
    if len(classes) > len(CLASS_COLORS):
        raise ValueError(f"plot_neighbors supports at most {len(CLASS_COLORS)} classes, got {len(classes)}.")

    fig, ax = plt.subplots(figsize=(6.5, 6))
    for i, row in enumerate(neighbor_rows):
        ax.plot(
            [x_new[0], X[row, 0]], [x_new[1], X[row, 1]],
            linestyle="--", linewidth=2, color=LINE_COLOR, zorder=1,
            label="Line to a neighbor" if i == 0 else None,
        )
    for label, color, marker in zip(classes, CLASS_COLORS, CLASS_MARKERS):
        points = X[y == label]
        ax.scatter(points[:, 0], points[:, 1], s=110, color=color, marker=marker,
                   edgecolor="white", linewidth=2, zorder=2, label=f"Class {label}")
    ax.scatter(x_new[0], x_new[1], s=260, color=INK, marker="*",
               edgecolor="white", linewidth=1, zorder=3, label="New point")

    for row, (x1, x2) in enumerate(X):
        ax.annotate(f"P{row + 1}", (x1, x2), xytext=(-8, 8), textcoords="offset points",
                    ha="right", color=INK)

    ax.set_title(f"The new point and its {len(neighbor_rows)} nearest neighbors")
    ax.set_xlabel("Feature 1 (no unit, toy data)")
    ax.set_ylabel("Feature 2 (no unit, toy data)")
    ax.set_aspect("equal")  # so that distances on screen match real distances
    ax.margins(0.12)
    ax.grid(color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=FIGURE_DPI)
    return fig
