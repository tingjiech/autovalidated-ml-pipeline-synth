# AutoValidated ML Pipeline Synth

A lightweight research prototype for studying **pre-validation in automatically generated machine-learning pipeline code**.

This project focuses on a narrow problem: when code is generated for cloud-native machine-learning workflows, the code often fails for mundane but costly reasons before training even begins: missing pipeline steps, invalid estimator choices, incompatible preprocessing, non-deterministic configuration, or metric leakage. This repository simulates those failure modes with small tabular ML tasks and evaluates whether a lightweight pre-validation layer can improve pipeline reliability before execution.

This is a research prototype. It uses synthetic data and small scikit-learn pipelines so that experiments run on a laptop in a few minutes.

## Research problem

**Can a lightweight static pre-validation layer reduce execution failures and improve reproducibility of generated tabular ML pipeline specifications?**

The prototype compares:

1. **Baseline method:** execute generated pipeline specifications directly.
2. **Improved method:** validate and repair pipeline specifications before execution using a small rule-based pre-validation layer.

The experiment measures whether pre-validation improves:

- pipeline execution success rate,
- valid metric availability,
- macro-F1 score on a synthetic classification task,
- reproducibility across repeated runs.

## Why the topic matters

Automated code generation and retrieval-augmented workflow construction are increasingly used for machine-learning automation. In cloud-native ML settings, small configuration errors can waste compute time, break CI jobs, and make experiments hard to reproduce. This repository studies one modest but technically meaningful component of that larger problem: validating generated pipeline specifications before running them.

## Repository structure

```text
autovalidated-ml-pipeline-synth/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── baseline.py
│   ├── model.py
│   ├── evaluation.py
│   └── visualization.py
├── experiments/
│   └── run_experiment.py
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

## Installation

```bash
git clone <your-repo-url>
cd autovalidated-ml-pipeline-synth
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py --n-specs 80 --seed 42
```

Run tests:

```bash
pytest
```

The experiment writes results to:

```text
outputs/results.csv
outputs/summary.json
outputs/success_rate.png
outputs/f1_distribution.png
outputs/reproducibility_gap.png
```

## Methodology summary

The prototype generates a synthetic binary classification dataset with numeric and categorical features. It then creates intentionally varied "generated" pipeline specifications. Some specifications are valid, while others contain realistic generation errors such as missing preprocessing, invalid model names, missing random seeds, unsupported scalers, or incompatible categorical handling.

The baseline executes each specification as-is. The improved method applies a lightweight rule-based pre-validator that checks and repairs the specification before execution. Both methods are evaluated on the same generated specifications and the same synthetic dataset.

## Example output

A typical run prints a compact summary like:

```text
Method comparison
-----------------
baseline:   success_rate=0.61, mean_macro_f1=0.71, mean_repro_gap=0.034
prevalidated: success_rate=0.96, mean_macro_f1=0.78, mean_repro_gap=0.006
```

Exact values may vary slightly by platform and scikit-learn version, but the experiment is seeded for reproducibility.

## Limitations

This project does not claim that rule-based validation solves code-generation reliability. It evaluates a small, controlled setting with synthetic data and tabular scikit-learn pipelines. The validators are deliberately simple and should be viewed as a transparent research baseline, not as production infrastructure.

See [`docs/limitations.md`](docs/limitations.md) for details.

## Future work

Possible extensions include validating real generated code snippets, adding schema-aware retrieval context, testing more pipeline operators, integrating unit-test generation, and comparing rule-based validation with learned repair models.

## Disclaimer

This repository is a research prototype. It is designed for reproducible experimentation and technical demonstration, not for production deployment.
