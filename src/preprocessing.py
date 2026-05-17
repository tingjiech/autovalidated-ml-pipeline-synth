"""Preprocessing and pre-validation utilities."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler


SUPPORTED_MODELS = {"logistic_regression", "random_forest", "linear_svm"}
SUPPORTED_SCALERS = {"standard", "minmax", "robust", "none"}
SUPPORTED_CATEGORICAL = {"onehot", "ordinal", "drop"}


def build_preprocessor(
    spec: dict[str, Any],
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Build a sklearn ``ColumnTransformer`` from a pipeline specification.

    Raises
    ------
    ValueError
        If the specification requests unsupported preprocessing.
    """
    scaler_name = spec.get("scaler")
    categorical_strategy = spec.get("categorical")

    if scaler_name not in SUPPORTED_SCALERS:
        raise ValueError(f"Unsupported scaler: {scaler_name}")
    if categorical_strategy not in SUPPORTED_CATEGORICAL:
        raise ValueError(f"Unsupported categorical strategy: {categorical_strategy}")

    if scaler_name == "standard":
        numeric_transformer = StandardScaler()
    elif scaler_name == "minmax":
        numeric_transformer = MinMaxScaler()
    elif scaler_name == "robust":
        numeric_transformer = RobustScaler()
    else:
        numeric_transformer = "passthrough"

    if categorical_strategy == "onehot":
        categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif categorical_strategy == "ordinal":
        categorical_transformer = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        categorical_transformer = "drop"

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )


def validate_and_repair_spec(spec: dict[str, Any], default_seed: int = 42) -> tuple[dict[str, Any], list[str]]:
    """Validate and repair a generated pipeline specification.

    This deliberately uses transparent rules rather than a complex learned
    repair model. The goal is to provide a reproducible improved method for
    comparison against direct execution.
    """
    repaired = deepcopy(spec)
    repairs: list[str] = []

    if repaired.get("model") not in SUPPORTED_MODELS:
        repaired["model"] = "logistic_regression"
        repairs.append("model->logistic_regression")

    if repaired.get("scaler") not in SUPPORTED_SCALERS:
        repaired["scaler"] = "standard"
        repairs.append("scaler->standard")

    if repaired.get("categorical") not in SUPPORTED_CATEGORICAL:
        repaired["categorical"] = "onehot"
        repairs.append("categorical->onehot")

    if repaired.get("random_state") is None:
        repaired["random_state"] = default_seed
        repairs.append("random_state->default")

    test_size = repaired.get("test_size")
    if not isinstance(test_size, (float, int)) or not (0.05 <= float(test_size) <= 0.5):
        repaired["test_size"] = 0.25
        repairs.append("test_size->0.25")

    return repaired, repairs
