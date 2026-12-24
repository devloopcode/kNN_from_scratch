"""Baselines, cross-validation and tuning (Steps 10 and 11)."""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from knn.config import N_FOLDS, RANDOM_SEED
from knn.estimators import KNNClassifier

MAIN_METRIC: str = "f1_macro"
LOGISTIC_MAX_ITER: int = 1000
PARAM_GRID: dict[str, list] = {
    "knn__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31, 51],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
}


def make_cv() -> StratifiedKFold:
    """The same folds for every experiment, so models are compared on the same rows."""
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)


def make_pipeline(**knn_params) -> Pipeline:
    """Scaling then kNN. Inside a pipeline, the scaler learns from the training folds only."""
    return Pipeline([("scale", StandardScaler()), ("knn", KNNClassifier(**knn_params))])


def baseline_models() -> dict[str, object]:
    """The models compared in Step 10."""
    return {
        "Most frequent class": DummyClassifier(strategy="most_frequent"),
        "kNN (k=5), not scaled": KNNClassifier(),
        "kNN (k=5), scaled": make_pipeline(),
        "Logistic regression, scaled": Pipeline(
            [("scale", StandardScaler()), ("model", LogisticRegression(max_iter=LOGISTIC_MAX_ITER))]
        ),
    }


def compare_models(models: dict[str, object], X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Cross-validate each model. One row per model, with the mean and spread over the folds."""
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=make_cv(), scoring=[MAIN_METRIC, "accuracy"])
        rows.append({
            "model": name,
            "macro_f1": scores["test_f1_macro"].mean(),
            "macro_f1_std": scores["test_f1_macro"].std(),
            "accuracy": scores["test_accuracy"].mean(),
        })
    return pd.DataFrame(rows).set_index("model")


def tune(X: pd.DataFrame, y: pd.Series) -> GridSearchCV:
    """Try every setting in PARAM_GRID with cross-validation, then refit the best on all of X."""
    return GridSearchCV(make_pipeline(), PARAM_GRID, scoring=MAIN_METRIC, cv=make_cv()).fit(X, y)


def results_table(search: GridSearchCV) -> pd.DataFrame:
    """Tidy tuning results, best first."""
    results = pd.DataFrame(search.cv_results_)
    table = results[[f"param_{name}" for name in PARAM_GRID] + ["mean_test_score", "std_test_score"]]
    table.columns = ["k", "weights", "metric", "macro_f1", "macro_f1_std"]
    return table.sort_values("macro_f1", ascending=False, kind="stable").reset_index(drop=True)
