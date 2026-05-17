"""Model construction for generated pipeline specifications."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import build_preprocessor


def build_estimator(spec: dict[str, Any]):
    """Build an estimator from a specification."""
    model_name = spec.get("model")
    random_state = spec.get("random_state")

    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=500, random_state=random_state)
    if model_name == "random_forest":
        return RandomForestClassifier(n_estimators=80, max_depth=8, random_state=random_state)
    if model_name == "linear_svm":
        return LinearSVC(max_iter=2000, random_state=random_state)

    raise ValueError(f"Unsupported model: {model_name}")


def build_pipeline(
    spec: dict[str, Any],
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Build a complete sklearn pipeline from a specification."""
    preprocessor = build_preprocessor(spec, numeric_features, categorical_features)
    estimator = build_estimator(spec)
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", estimator),
        ]
    )
