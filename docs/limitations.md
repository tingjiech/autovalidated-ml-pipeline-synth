# Limitations

This repository is intentionally narrow.

1. **Synthetic data only.** The dataset is designed for controlled experimentation, not for representing a production workload.
2. **Structured specifications, not free-form code.** The prototype validates dictionaries that stand in for generated pipeline plans. It does not parse arbitrary Python code.
3. **Simple repair rules.** The pre-validation method is transparent and reproducible, but it is not adaptive or learned.
4. **Limited pipeline operators.** Only a small set of scikit-learn models and preprocessing choices are included.
5. **No distributed execution.** The experiment is inspired by cloud-native ML workflow reliability, but it runs locally.
6. **No security claims.** The validator is not a sandbox, static analyzer, or security tool.
7. **Evaluation scope is small.** Success rate and reproducibility are useful signals, but they do not fully measure maintainability, robustness, or production readiness.

The project should therefore be read as a focused research prototype rather than a complete workflow platform.
