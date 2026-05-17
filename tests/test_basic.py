"""Basic tests for the research prototype."""

from src.data_generator import generate_pipeline_specs, generate_synthetic_dataset
from src.evaluation import evaluate_specs
from src.preprocessing import validate_and_repair_spec


def test_dataset_generation_shapes():
    dataset = generate_synthetic_dataset(n_samples=100, random_state=7)
    assert dataset.X.shape[0] == 100
    assert len(dataset.y) == 100
    assert len(dataset.numeric_features) == 8
    assert len(dataset.categorical_features) == 2


def test_validator_repairs_invalid_spec():
    spec = {
        "spec_id": 0,
        "model": "unsupported_model",
        "scaler": "bad_scaler",
        "categorical": None,
        "random_state": None,
        "test_size": 1.2,
    }
    repaired, repairs = validate_and_repair_spec(spec)
    assert repaired["model"] == "logistic_regression"
    assert repaired["scaler"] == "standard"
    assert repaired["categorical"] == "onehot"
    assert repaired["random_state"] == 42
    assert repaired["test_size"] == 0.25
    assert len(repairs) == 5


def test_prevalidated_runs_on_small_experiment():
    dataset = generate_synthetic_dataset(n_samples=120, random_state=3)
    specs = generate_pipeline_specs(n_specs=4, seed=3)
    results = evaluate_specs(specs, dataset, split_seed=3)
    prevalidated = results[results["method"] == "prevalidated"]
    assert prevalidated["success"].all()
