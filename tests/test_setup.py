"""Checks that the project is installed and its paths are right (Step 0)."""

from knn import config


def test_project_root_is_the_real_root() -> None:
    """Protects against saving files in the wrong place."""
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()


def test_output_folders_are_inside_the_project() -> None:
    """Protects against writing outside the project."""
    for folder in (config.DATA_RAW_DIR, config.MODELS_DIR, config.FIGURES_DIR, config.REPORTS_DIR):
        assert folder.is_relative_to(config.PROJECT_ROOT)
