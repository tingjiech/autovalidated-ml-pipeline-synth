"""Run the reproducible pre-validation experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Allow running this file directly from the repository root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_generator import generate_pipeline_specs, generate_synthetic_dataset
from src.evaluation import evaluate_specs, summarize_results
from src.visualization import (
    plot_f1_distribution,
    plot_reproducibility_gap,
    plot_success_rate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run generated-pipeline pre-validation experiment.")
    parser.add_argument("--n-specs", type=int, default=80, help="Number of generated pipeline specs.")
    parser.add_argument("--n-samples", type=int, default=1200, help="Number of synthetic data rows.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for data, specs, and splits.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for result artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = generate_synthetic_dataset(n_samples=args.n_samples, random_state=args.seed)
    specs = generate_pipeline_specs(n_specs=args.n_specs, seed=args.seed)
    results = evaluate_specs(specs, dataset, split_seed=args.seed)
    summary = summarize_results(results)

    results.to_csv(output_dir / "results.csv", index=False)
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_success_rate(results, output_dir / "success_rate.png")
    plot_f1_distribution(results, output_dir / "f1_distribution.png")
    plot_reproducibility_gap(results, output_dir / "reproducibility_gap.png")

    print("Method comparison")
    print("-----------------")
    for method in sorted(summary):
        stats = summary[method]
        print(
            f"{method}: "
            f"success_rate={stats['success_rate']:.2f}, "
            f"mean_macro_f1={stats['mean_macro_f1_successful']:.3f}, "
            f"mean_repro_gap={stats['mean_reproducibility_gap_successful']:.4f}"
        )
    print(f"\nArtifacts written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
