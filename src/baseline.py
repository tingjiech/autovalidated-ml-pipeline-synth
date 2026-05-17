"""Baseline execution helper.

The baseline is intentionally simple: it executes generated pipeline
specifications directly, without validation or repair.
"""

from __future__ import annotations

import pandas as pd

from src.data_generator import DatasetBundle
from src.evaluation import evaluate_spec


def run_baseline(specs: list[dict], dataset: DatasetBundle, split_seed: int = 42) -> pd.DataFrame:
    """Run direct execution for each generated specification."""
    return pd.DataFrame(
        [evaluate_spec(spec, dataset, method="baseline", split_seed=split_seed) for spec in specs]
    )
