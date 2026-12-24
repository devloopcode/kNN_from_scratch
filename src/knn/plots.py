"""Plots, saved to figures/ (from Step 1)."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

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


# --- Part B ---------------------------------------------------------------

MAIN_COLOR: str = CLASS_COLORS[0]
CONTEXT_COLOR: str = "#d0d0d0"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", MAIN_COLOR, "#0d2f57"])
BLUE_GRAY_RED = LinearSegmentedColormap.from_list("blue_gray_red", [MAIN_COLOR, "#f0f0f0", "#ec4647"])
DARK_CELL: float = 0.45  # cells above this share of the maximum get white text


def _finish(fig: Figure, save_path: Path) -> Figure:
    """Tidy the layout and save the figure."""
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=FIGURE_DPI)
    return fig


def _clean_axes(ax: Axes, grid_axis: str) -> None:
    ax.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_bars(values: pd.Series, title: str, x_label: str, y_label: str, save_path: Path, fmt: str = "{:,.0f}") -> Figure:
    """Horizontal bars, one per index entry, in the given order from top to bottom."""
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(values) + 1.6))
    bars = ax.barh(values.index[::-1].astype(str), values.to_numpy()[::-1], height=0.6, color=MAIN_COLOR)
    ax.bar_label(bars, labels=[fmt.format(value) for value in values.to_numpy()[::-1]], padding=4, color=INK)
    ax.set(title=title, xlabel=x_label, ylabel=y_label)
    ax.margins(x=0.12)
    _clean_axes(ax, "x")
    return _finish(fig, save_path)


def plot_feature_ranges(X: pd.DataFrame, save_path: Path) -> Figure:
    """The smallest to largest value of each feature, on a log scale."""
    order = X.median().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hlines(order, X[order].min(), X[order].max(), color=MAIN_COLOR, linewidth=2, label="Minimum to maximum")
    ax.plot(X[order].median(), order, "o", color=INK, markersize=7, label="Median")
    ax.set_xscale("log")
    ax.set(title="Features live on very different scales", xlabel="Value (log scale, each feature in its own unit)", ylabel="Feature")
    _clean_axes(ax, "x")
    ax.legend(loc="lower right", frameon=False)
    return _finish(fig, save_path)


def plot_correlation(X: pd.DataFrame, save_path: Path) -> Figure:
    """Correlation between every pair of features."""
    correlation = X.corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(correlation, cmap=BLUE_GRAY_RED, vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation)), correlation.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(correlation)), correlation.columns)
    ax.set(title="Many features repeat the same information", xlabel="Feature", ylabel="Feature")
    fig.colorbar(image, ax=ax, label="Correlation (no unit)", shrink=0.8)
    return _finish(fig, save_path)


def plot_class_panels(X: pd.DataFrame, y: pd.Series, x_name: str, y_name: str, save_path: Path) -> Figure:
    """One panel per class: that class in blue, all the other beans in gray."""
    classes = np.unique(y)
    n_columns = 4
    n_rows = int(np.ceil(len(classes) / n_columns))
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(12, 3.2 * n_rows), sharex=True, sharey=True, squeeze=False)
    for ax, label in zip(axes.flat, classes):
        mine = (y == label).to_numpy()
        ax.scatter(X.loc[~mine, x_name], X.loc[~mine, y_name], s=3, color=CONTEXT_COLOR, rasterized=True, label="Other classes")
        ax.scatter(X.loc[mine, x_name], X.loc[mine, y_name], s=3, color=MAIN_COLOR, rasterized=True, label="This class")
        ax.set_title(label)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))  # few ticks, so the labels do not touch
        _clean_axes(ax, "both")
    for ax in axes.flat[len(classes):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", frameon=False, markerscale=4)
    fig.suptitle(f"{y_name} against {x_name}, one class at a time")
    fig.supxlabel(f"{x_name} (pixels)")
    fig.supylabel(f"{y_name} (no unit)")
    return _finish(fig, save_path)


def plot_lines(table: pd.DataFrame, title: str, x_label: str, y_label: str, save_path: Path, log: bool = False) -> Figure:
    """One line per column (at most 3), with the index on the x axis."""
    if table.shape[1] > len(CLASS_COLORS):
        raise ValueError(f"plot_lines supports at most {len(CLASS_COLORS)} lines, got {table.shape[1]}.")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for name, color, marker in zip(table.columns, CLASS_COLORS, CLASS_MARKERS):
        ax.plot(table.index, table[name], color=color, marker=marker, linewidth=2, markersize=7, label=name)
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set(title=title, xlabel=x_label, ylabel=y_label)
    _clean_axes(ax, "both")
    if table.shape[1] > 1:
        ax.legend(frameon=False)
    return _finish(fig, save_path)


def plot_confusion(matrix: np.ndarray, labels: Sequence[str], title: str, save_path: Path) -> Figure:
    """Counts of true class (rows) against predicted class (columns). Color = share of the row."""
    matrix = np.asarray(matrix)
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(shares, cmap=BLUES, vmin=0, vmax=1)
    for (row, column), count in np.ndenumerate(matrix):
        ax.text(column, row, f"{count:,}", ha="center", va="center", color="white" if shares[row, column] > DARK_CELL else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(title=title, xlabel="Predicted class", ylabel="True class")
    fig.colorbar(image, ax=ax, label="Share of the true class", shrink=0.8)
    return _finish(fig, save_path)
