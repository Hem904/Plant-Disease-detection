"""Tests for plant_disease.models.train and plant_disease.models.evaluate.

Uses a tiny synthetic (non-image) feature dataset so the ML pipeline
logic can be validated fast, without depending on image I/O.
"""

from __future__ import annotations

import numpy as np
import pytest

from plant_disease.config import Config
from plant_disease.models.evaluate import compute_metrics, get_feature_importance
from plant_disease.models.train import TrainingError, build_pipeline, refit_on_combined, select_best_model


@pytest.fixture
def tiny_synthetic_split():
    rng = np.random.RandomState(0)
    n_per_class = 30
    x0 = rng.normal(loc=0.0, scale=1.0, size=(n_per_class, 4))
    x1 = rng.normal(loc=4.0, scale=1.0, size=(n_per_class, 4))
    x = np.vstack([x0, x1])
    y = np.array([0] * n_per_class + [1] * n_per_class)

    perm = rng.permutation(len(y))
    x, y = x[perm], y[perm]

    n_train = 40
    n_val = 10
    return (
        x[:n_train],
        y[:n_train],
        x[n_train : n_train + n_val],
        y[n_train : n_train + n_val],
        x[n_train + n_val :],
        y[n_train + n_val :],
    )


def test_build_pipeline_known_models():
    for name in ("logistic_regression", "random_forest", "svm"):
        pipeline = build_pipeline(name, seed=42)
        assert "scaler" in pipeline.named_steps
        assert "clf" in pipeline.named_steps


def test_build_pipeline_rejects_unknown_model():
    with pytest.raises(TrainingError):
        build_pipeline("not_a_model", seed=42)


def test_training_pipeline_fits_on_tiny_synthetic_dataset(config: Config, tiny_synthetic_split):
    x_train, y_train, x_val, y_val, x_test, y_test = tiny_synthetic_split

    results, best_result = select_best_model(x_train, y_train, x_val, y_val, config)

    assert len(results) == 3
    assert best_result.name in {r.name for r in results}
    # A near-perfectly-separable synthetic dataset should be classified very well.
    assert best_result.val_macro_f1 > 0.8

    final_pipeline = refit_on_combined(best_result, x_train, y_train, x_val, y_val, config.seed)
    predictions = final_pipeline.predict(x_test)
    assert predictions.shape == y_test.shape


def test_compute_metrics_reports_expected_keys(tiny_synthetic_split):
    _, _, _, _, x_test, y_test = tiny_synthetic_split
    # Perfect predictions for a simple, well-defined metrics sanity check.
    y_pred = y_test.copy()
    metrics = compute_metrics(y_test, y_pred, class_names=["ClassA", "ClassB"])

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert "confusion_matrix" in metrics
    assert "classification_report" in metrics
    assert metrics["n_samples"] == len(y_test)


def test_compute_metrics_rejects_empty_input():
    from plant_disease.models.evaluate import EvaluationError

    with pytest.raises(EvaluationError):
        compute_metrics(np.array([]), np.array([]), class_names=["A", "B"])


def test_get_feature_importance_for_random_forest(config: Config, tiny_synthetic_split):
    x_train, y_train, _, _, _, _ = tiny_synthetic_split
    pipeline = build_pipeline("random_forest", seed=config.seed)
    pipeline.fit(x_train, y_train)
    importance = get_feature_importance(pipeline, ["f0", "f1", "f2", "f3"])
    assert importance is not None
    assert set(importance.keys()) == {"f0", "f1", "f2", "f3"}


def test_get_feature_importance_none_for_unsupported_model(config: Config, tiny_synthetic_split):
    x_train, y_train, _, _, _, _ = tiny_synthetic_split
    pipeline = build_pipeline("svm", seed=config.seed)
    pipeline.set_params(clf__kernel="rbf")
    pipeline.fit(x_train, y_train)
    importance = get_feature_importance(pipeline, ["f0", "f1", "f2", "f3"])
    assert importance is None
