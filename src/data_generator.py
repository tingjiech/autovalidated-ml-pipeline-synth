"""Synthetic data generation for tabular ML pipeline experiments."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


@dataclass(frozen=True)
class DatasetBundle:
    """Container for a generated tabular classification dataset."""

    X: pd.DataFrame
    y: pd.Series
    numeric_features: list[str]
    categorical_features: list[str]


def generate_synthetic_dataset(
    n_samples: int = 1200,
    random_state: int = 42,
) -> DatasetBundle:
    """Generate a small mixed-type binary classification dataset.

    Numeric features come from ``make_classification``. Two categorical
    features are derived from noisy numeric thresholds so that categorical
    preprocessing is meaningful but not dominant.
    """
    rng = np.random.default_rng(random_state)
    X_num, y = make_classification(
        n_samples=n_samples,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        n_repeated=0,
        n_classes=2,
        flip_y=0.04,
        class_sep=1.0,
        random_state=random_state,
    )

    numeric_features = [f"num_{i}" for i in range(X_num.shape[1])]
    X = pd.DataFrame(X_num, columns=numeric_features)

    risk_bucket = pd.qcut(
        X["num_0"] + 0.35 * rng.normal(size=n_samples),
        q=3,
        labels=["low", "medium", "high"],
    ).astype(str)
    device_class = np.where(
        X["num_1"] + rng.normal(scale=0.6, size=n_samples) > 0,
        "edge",
        "cloud",
    )

    X["risk_bucket"] = risk_bucket
    X["device_class"] = device_class

    categorical_features = ["risk_bucket", "device_class"]
    return DatasetBundle(
        X=X,
        y=pd.Series(y, name="target"),
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )


def generate_pipeline_specs(n_specs: int = 80, seed: int = 42) -> list[dict]:
    """Create pseudo-generated pipeline specifications.

    The specifications intentionally include realistic generation errors:
    unknown model names, missing preprocessing, invalid scalers, omitted seeds,
    and categorical encoding mistakes.
    """
    rng = np.random.default_rng(seed)
    model_choices = [
        "logistic_regression",
        "random_forest",
        "linear_svm",
        "xgboost",  # unsupported in this lightweight prototype
        None,
    ]
    scaler_choices = ["standard", "minmax", "robust", "none", "quantile_magic"]
    categorical_choices = ["onehot", "ordinal", "drop", "none", None]

    specs: list[dict] = []
    for idx in range(n_specs):
        spec = {
            "spec_id": idx,
            "model": rng.choice(model_choices, p=[0.36, 0.30, 0.18, 0.08, 0.08]),
            "scaler": rng.choice(scaler_choices, p=[0.42, 0.16, 0.12, 0.20, 0.10]),
            "categorical": rng.choice(categorical_choices, p=[0.50, 0.10, 0.20, 0.10, 0.10]),
            "random_state": int(rng.integers(0, 10_000)) if rng.random() > 0.22 else None,
            "test_size": float(rng.choice([0.2, 0.25, 0.3, 1.2, -0.1], p=[0.34, 0.28, 0.26, 0.06, 0.06])),
        }
        # Avoid numpy scalar leakage in JSON/CSV outputs.
        spec = {k: (v.item() if hasattr(v, "item") else v) for k, v in spec.items()}
        specs.append(spec)
    return specs
