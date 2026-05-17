"""Evaluation routines for baseline and prevalidated generated pipelines."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src.data_generator import DatasetBundle
from src.model import build_pipeline
from src.preprocessing import validate_and_repair_spec


def _execute_once(
    spec: dict[str, Any],
    dataset: DatasetBundle,
    split_seed: int,
) -> dict[str, Any]:
    """Train and evaluate one pipeline specification once."""
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=spec.get("test_size"),
        stratify=dataset.y,
        random_state=split_seed,
    )
    pipeline = build_pipeline(spec, dataset.numeric_features, dataset.categorical_features)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
    }


def evaluate_spec(
    original_spec: dict[str, Any],
    dataset: DatasetBundle,
    method: str,
    split_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a single specification under the chosen method.

    ``method='baseline'`` executes the specification directly.
    ``method='prevalidated'`` repairs it first.
    """
    start = time.perf_counter()
    repairs: list[str] = []
    spec = dict(original_spec)

    if method == "prevalidated":
        spec, repairs = validate_and_repair_spec(spec, default_seed=split_seed)
    elif method != "baseline":
        raise ValueError(f"Unknown method: {method}")

    try:
        first = _execute_once(spec, dataset, split_seed=split_seed)
        second = _execute_once(spec, dataset, split_seed=split_seed)
        success = True
        error = ""
        macro_f1 = first["macro_f1"]
        accuracy = first["accuracy"]
        reproducibility_gap = abs(first["macro_f1"] - second["macro_f1"])
    except Exception as exc:  # Experiment records failures instead of hiding them.
        success = False
        error = exc.__class__.__name__ + ": " + str(exc)
        macro_f1 = np.nan
        accuracy = np.nan
        reproducibility_gap = np.nan

    elapsed = time.perf_counter() - start
    return {
        "spec_id": original_spec.get("spec_id"),
        "method": method,
        "success": success,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "reproducibility_gap": reproducibility_gap,
        "n_repairs": len(repairs),
        "repairs": ";".join(repairs),
        "elapsed_seconds": elapsed,
        "error": error,
        "original_model": original_spec.get("model"),
        "original_scaler": original_spec.get("scaler"),
        "original_categorical": original_spec.get("categorical"),
    }


def evaluate_specs(
    specs: list[dict[str, Any]],
    dataset: DatasetBundle,
    split_seed: int = 42,
) -> pd.DataFrame:
    """Evaluate all specifications with baseline and prevalidated methods."""
    rows = []
    for spec in specs:
        rows.append(evaluate_spec(spec, dataset, method="baseline", split_seed=split_seed))
        rows.append(evaluate_spec(spec, dataset, method="prevalidated", split_seed=split_seed))
    return pd.DataFrame(rows)


def summarize_results(results: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Aggregate experimental results by method."""
    summary: dict[str, dict[str, float]] = {}
    for method, group in results.groupby("method"):
        successful = group[group["success"]]
        summary[method] = {
            "n_specs": int(group.shape[0]),
            "success_rate": float(group["success"].mean()),
            "mean_macro_f1_successful": float(successful["macro_f1"].mean()) if not successful.empty else float("nan"),
            "mean_accuracy_successful": float(successful["accuracy"].mean()) if not successful.empty else float("nan"),
            "mean_reproducibility_gap_successful": float(successful["reproducibility_gap"].mean()) if not successful.empty else float("nan"),
            "mean_elapsed_seconds": float(group["elapsed_seconds"].mean()),
            "mean_repairs": float(group["n_repairs"].mean()),
        }
    return summary
