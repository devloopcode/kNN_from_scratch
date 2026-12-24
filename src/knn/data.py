"""Download, load, clean and split the data (Steps 6 to 8)."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from knn.config import DATA_INTERIM_DIR, DATA_PROCESSED_DIR, DATA_RAW_DIR, RANDOM_SEED, TEST_SIZE

UCI_DATASET_ID: int = 602
TARGET: str = "Class"
RAW_PATH: Path = DATA_RAW_DIR / "dry_bean.csv"
CLEAN_PATH: Path = DATA_INTERIM_DIR / "dry_bean_clean.parquet"
TRAIN_PATH: Path = DATA_PROCESSED_DIR / "train.parquet"
TEST_PATH: Path = DATA_PROCESSED_DIR / "test.parquet"


def download_raw() -> Path:
    """Download the Dry Bean data from UCI once. An existing raw file is never overwritten."""
    if not RAW_PATH.exists():
        from ucimlrepo import fetch_ucirepo  # imported here: only needed for the download

        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        fetch_ucirepo(id=UCI_DATASET_ID).data.original.to_csv(RAW_PATH, index=False)
    return RAW_PATH


def load_raw() -> pd.DataFrame:
    """Read the raw file, unchanged."""
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"{RAW_PATH} not found. Run download_raw() first.")
    return pd.read_csv(RAW_PATH)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a new table without exact copies of earlier rows. Stops if a value is missing."""
    if TARGET not in raw.columns:
        raise ValueError(f"Column {TARGET!r} is missing. Found: {list(raw.columns)}.")
    n_missing = int(raw.isna().sum().sum())
    if n_missing:
        raise ValueError(f"Found {n_missing} missing values. Decide how to handle them before cleaning.")
    return raw.drop_duplicates().reset_index(drop=True)


def split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) with the same class shares in both."""
    train, test = train_test_split(data, test_size=TEST_SIZE, stratify=data[TARGET], random_state=RANDOM_SEED)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def save_table(table: pd.DataFrame, path: Path) -> None:
    """Save a table as parquet, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)


def features_and_target(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate X (n_samples, n_features) from y (n_samples,)."""
    return table.drop(columns=TARGET), table[TARGET]


def load_train() -> tuple[pd.DataFrame, pd.Series]:
    """Load the training features and labels."""
    return features_and_target(pd.read_parquet(TRAIN_PATH))
