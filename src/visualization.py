"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def plot_success_rate(results: pd.DataFrame, output_path: str | Path) -> None:
    """Plot success rate by method."""
    rates = results.groupby("method")["success"].mean().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    rates.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Execution success rate")
    ax.set_xlabel("Method")
    ax.set_title("Pipeline execution success")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_f1_distribution(results: pd.DataFrame, output_path: str | Path) -> None:
    """Plot macro-F1 distribution for successful runs."""
    successful = results[results["success"]].copy()
    fig, ax = plt.subplots(figsize=(6, 4))
    successful.boxplot(column="macro_f1", by="method", ax=ax)
    ax.set_ylabel("Macro-F1")
    ax.set_xlabel("Method")
    ax.set_title("Macro-F1 for successful runs")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_reproducibility_gap(results: pd.DataFrame, output_path: str | Path) -> None:
    """Plot reproducibility gap for successful runs."""
    successful = results[results["success"]].copy()
    fig, ax = plt.subplots(figsize=(6, 4))
    successful.boxplot(column="reproducibility_gap", by="method", ax=ax)
    ax.set_ylabel("|F1 run 1 - F1 run 2|")
    ax.set_xlabel("Method")
    ax.set_title("Reproducibility gap")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
