"""Metrics and the final test evaluation (Step 12)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from knn.config import RANDOM_SEED, REPORTS_DIR
from knn.data import TEST_PATH, features_and_target

METRICS_PATH: Path = REPORTS_DIR / "metrics.json"
N_BOOTSTRAP: int = 1000


def per_class_table(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Precision, recall, F1 and number of rows for each class."""
    labels = np.unique(y_true)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    return pd.DataFrame({"precision": precision, "recall": recall, "f1": f1, "rows": support}, index=labels)


def bootstrap_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """95% interval for macro-F1, from resampling the rows with replacement."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(RANDOM_SEED)
    scores = []
    for _ in range(N_BOOTSTRAP):
        rows = rng.integers(0, len(y_true), size=len(y_true))
        scores.append(f1_score(y_true[rows], y_pred[rows], average="macro"))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def summarize(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """All the numbers we report, ready to be saved as JSON."""
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "macro_f1_95_interval": list(bootstrap_macro_f1(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": per_class_table(y_true, y_pred).to_dict(orient="index"),
        "labels": np.unique(y_true).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def load_metrics() -> dict:
    """Read reports/metrics.json."""
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}


def save_metrics(name: str, values: dict) -> None:
    """Add one section to reports/metrics.json, keeping the others."""
    METRICS_PATH.write_text(json.dumps(load_metrics() | {name: values}, indent=2) + "\n")


def run_final_test_once(model) -> dict:
    """Score a fitted model on the test set, once. Later calls return the saved result."""
    saved = load_metrics()
    if "test" in saved:
        print("The test set was already used: showing the saved result.")
        return saved["test"]
    X_test, y_test = features_and_target(pd.read_parquet(TEST_PATH))
    result = summarize(y_test, model.predict(X_test))
    save_metrics("test", result)
    return result
