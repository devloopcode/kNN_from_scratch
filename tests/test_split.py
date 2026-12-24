"""Tests for cleaning and the train/test split (Steps 7 and 8)."""

import numpy as np
import pandas as pd
import pytest

from knn.config import RANDOM_SEED, TEST_SIZE
from knn.data import TARGET, clean, split


@pytest.fixture
def table() -> pd.DataFrame:
    """200 rows with an uncommon class (10%)."""
    values = np.random.default_rng(RANDOM_SEED).normal(size=(200, 2))
    return pd.DataFrame(values, columns=["a", "b"]).assign(**{TARGET: ["common"] * 180 + ["rare"] * 20})


def test_clean_removes_only_exact_copies(table) -> None:
    """Protects against losing real rows, or changing the caller's table."""
    with_copies = pd.concat([table, table.head(3)], ignore_index=True)
    pd.testing.assert_frame_equal(clean(with_copies), table)
    assert len(with_copies) == 203


def test_clean_refuses_missing_values(table) -> None:
    """Protects against missing values passing silently."""
    table.loc[0, "a"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        clean(table)


def test_split_keeps_every_row_once(table) -> None:
    """Protects against the same bean being in both train and test."""
    train, test = split(table)
    assert len(test) == TEST_SIZE * len(table)
    pd.testing.assert_frame_equal(
        pd.concat([train, test]).sort_values("a", ignore_index=True), table.sort_values("a", ignore_index=True)
    )


def test_split_keeps_class_shares(table) -> None:
    """Protects the rare class from being missing in the test set."""
    for part in split(table):
        assert (part[TARGET] == "rare").mean() == pytest.approx(0.1)


def test_split_is_repeatable(table) -> None:
    """Protects against a different test set on every run."""
    pd.testing.assert_frame_equal(split(table)[1], split(table)[1])
