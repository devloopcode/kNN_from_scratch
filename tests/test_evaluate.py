"""Tests for evaluate.py (Step 12)."""

import numpy as np
import pandas as pd
import pytest

from knn import evaluate


def test_per_class_table_by_hand() -> None:
    """Protects against swapping precision and recall."""
    table = evaluate.per_class_table(np.array(["a", "a", "b", "b"]), np.array(["a", "b", "b", "b"]))
    assert table.loc["a", ["precision", "recall"]].tolist() == [1.0, 0.5]
    assert table.loc["b", ["precision", "recall"]].tolist() == [pytest.approx(2 / 3), 1.0]


def test_final_test_runs_only_once(tmp_path, monkeypatch) -> None:
    """Protects the test set from being used again after the first score."""
    monkeypatch.setattr(evaluate, "METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(evaluate, "TEST_PATH", tmp_path / "test.parquet")
    pd.DataFrame({"x": [0.0, 1.0], "Class": ["a", "b"]}).to_parquet(tmp_path / "test.parquet")

    class CountingModel:
        calls = 0

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            self.calls += 1
            return np.array(["a", "b"])

    model = CountingModel()
    first = evaluate.run_final_test_once(model)
    assert evaluate.run_final_test_once(model) == first
    assert model.calls == 1
