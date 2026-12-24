"""Paths and constants shared by the whole project."""

from pathlib import Path

# config.py is in <root>/src/knn/, so the project root is two folders above knn/.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM_DIR: Path = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

# One seed for everything random, so results can be reproduced.
RANDOM_SEED: int = 42

# Share of the rows kept for the final test (Step 8).
TEST_SIZE: float = 0.2

# Number of cross-validation folds (Steps 10 to 14).
N_FOLDS: int = 5

# Resolution of saved plots, in dots per inch.
FIGURE_DPI: int = 150
