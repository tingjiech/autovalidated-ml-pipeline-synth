# Methodology

## Research question

Can lightweight pre-validation improve the reliability and reproducibility of automatically generated machine-learning pipeline specifications?

## Experimental setting

The experiment uses a synthetic binary classification dataset with numeric and categorical features. The data are intentionally small so the full experiment can run on a laptop in a few minutes.

The system then creates pseudo-generated pipeline specifications. These specifications represent the kind of structured plan that might be produced by a code-generation or workflow-generation component before being converted into executable ML code.

## Failure modes

The generated specifications include controlled errors:

- unsupported model names,
- unsupported scaler names,
- missing random seeds,
- invalid train/test split sizes,
- missing or unsupported categorical preprocessing.

These are not meant to cover all possible code-generation failures. They are a narrow, reproducible proxy for pre-execution reliability problems.

## Compared methods

### Baseline: direct execution

The baseline attempts to build and run each generated specification exactly as written. Invalid specifications fail during preprocessing, model construction, data splitting, or fitting.

### Improved method: rule-based pre-validation

The improved method validates each specification before execution and repairs common issues using transparent rules:

- unsupported model names are replaced with logistic regression,
- unsupported scalers are replaced with standard scaling,
- unsupported categorical handling is replaced with one-hot encoding,
- missing random seeds are replaced with a fixed default seed,
- invalid test split sizes are replaced with 0.25.

## Metrics

The experiment reports:

- **Execution success rate:** fraction of pipeline specifications that run successfully.
- **Macro-F1:** classification performance for successful runs.
- **Accuracy:** additional classification metric for successful runs.
- **Reproducibility gap:** absolute difference between two repeated macro-F1 scores using the same repaired or unrepaired specification.
- **Number of repairs:** how many validation changes were applied.

## Reproducibility

The experiment uses seeded data generation, seeded specification generation, and seeded train/test splits. Results are written to CSV and JSON files, and plots are generated from the saved results.
