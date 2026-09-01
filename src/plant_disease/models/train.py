"""Model training, hyperparameter search, and model selection.

Design decisions
----------------
- Every classifier is wrapped in a ``Pipeline(StandardScaler, classifier)``
  so that ``GridSearchCV`` fits the scaler **only on each CV fold's
  training portion** — this is what prevents scaling-related data
  leakage, rather than scaling the whole training set up front.
- The **validation set** (not the training set, and not the test set)
  decides which of the three model families is best. Training
  accuracy is never used as a selection criterion, since it does not
  reflect generalization.
- The **test set** is only ever touched once, in the final evaluation
  script, after model selection is complete.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from plant_disease.config import Config

logger = logging.getLogger(__name__)

_MODEL_REGISTRY = {
    # class_weight="balanced" reweights each class inversely proportional to
    # its frequency, so rare classes contribute as much to the loss as common
    # ones. PlantVillage's per-class counts vary substantially, which
    # otherwise biases these models toward predicting majority classes --
    # directly hurting macro F1, the metric used for model selection.
    "logistic_regression": lambda seed: LogisticRegression(random_state=seed, class_weight="balanced"),
    "random_forest": lambda seed: RandomForestClassifier(random_state=seed, class_weight="balanced"),
    "svm": lambda seed: SVC(random_state=seed, class_weight="balanced"),
}

class TrainingError(Exception):
    """Raised for invalid training configuration or data."""


@dataclass
class ModelSearchResult:
    """Everything produced by tuning one model family."""

    name: str
    best_estimator: Pipeline
    best_params: dict[str, Any]
    cv_mean_score: float
    cv_std_score: float
    val_macro_f1: float
    val_accuracy: float


def _count_param_combos(param_grid: dict[str, list]) -> int:
    """Count how many hyperparameter combinations a grid expands to (for logging/ETA context)."""
    count = 1
    for values in param_grid.values():
        count *= len(values)
    return count


def build_pipeline(model_name: str, seed: int) -> Pipeline:
    """Build a ``StandardScaler -> classifier`` pipeline for the named model."""
    if model_name not in _MODEL_REGISTRY:
        raise TrainingError(f"Unknown model '{model_name}'. Available: {list(_MODEL_REGISTRY)}")
    classifier = _MODEL_REGISTRY[model_name](seed)
    return Pipeline([("scaler", StandardScaler()), ("clf", classifier)])


def tune_model(
    model_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: Config,
) -> tuple[Pipeline, dict[str, Any], float, float]:
    """Run GridSearchCV for one model family on the training data only.

    Returns
    -------
    (best_estimator, best_params, cv_mean_score, cv_std_score)
    """
    pipeline = build_pipeline(model_name, config.seed)
    param_grid = config.models[model_name]["param_grid"]

    cv = StratifiedKFold(n_splits=config.training.cv_folds, shuffle=True, random_state=config.seed)
    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring=config.training.scoring,
        cv=cv,
        n_jobs=config.training.n_jobs,
        refit=True,
        verbose=config.training.verbose,
    )
    logger.info("Starting GridSearchCV for '%s' (%d param combos x %d folds)...", model_name,
                _count_param_combos(param_grid), config.training.cv_folds)
    search.fit(x_train, y_train)

    best_index = search.best_index_
    cv_mean = float(search.cv_results_["mean_test_score"][best_index])
    cv_std = float(search.cv_results_["std_test_score"][best_index])

    logger.info(
        "[%s] best params=%s | CV %s = %.4f +/- %.4f",
        model_name,
        search.best_params_,
        config.training.scoring,
        cv_mean,
        cv_std,
    )
    return search.best_estimator_, search.best_params_, cv_mean, cv_std


def select_best_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: Config,
) -> tuple[list[ModelSearchResult], ModelSearchResult]:
    """Tune every configured model family and select the best on the validation set.

    Selection criterion: highest macro F1 on the held-out validation
    set (ties broken by validation accuracy). This is a clearly defined,
    generalization-oriented criterion — never training accuracy.
    """
    results: list[ModelSearchResult] = []

    for model_name in _MODEL_REGISTRY:
        if model_name not in config.models:
            raise TrainingError(f"Missing config.models entry for '{model_name}'")

        best_estimator, best_params, cv_mean, cv_std = tune_model(model_name, x_train, y_train, config)

        val_predictions = best_estimator.predict(x_val)
        val_macro_f1 = float(f1_score(y_val, val_predictions, average="macro"))
        val_accuracy = float(np.mean(val_predictions == y_val))

        logger.info(
            "[%s] validation macro_f1=%.4f accuracy=%.4f", model_name, val_macro_f1, val_accuracy
        )

        results.append(
            ModelSearchResult(
                name=model_name,
                best_estimator=best_estimator,
                best_params=best_params,
                cv_mean_score=cv_mean,
                cv_std_score=cv_std,
                val_macro_f1=val_macro_f1,
                val_accuracy=val_accuracy,
            )
        )

    best_result = max(results, key=lambda r: (r.val_macro_f1, r.val_accuracy))
    logger.info(
        "Selected best model: %s (validation macro_f1=%.4f)", best_result.name, best_result.val_macro_f1
    )
    return results, best_result


def refit_on_combined(
    best_result: ModelSearchResult,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> Pipeline:
    """Refit the selected model's pipeline (with its tuned hyperparameters) on train+val.

    Once a model family and its hyperparameters are chosen using the
    validation set, refitting on the combined train+val data (before
    final testing) uses the available labeled data more fully without
    touching the test set or re-running model selection.
    """
    final_pipeline = build_pipeline(best_result.name, seed)
    final_pipeline.set_params(**best_result.best_params)

    x_combined = np.concatenate([x_train, x_val], axis=0)
    y_combined = np.concatenate([y_train, y_val], axis=0)
    final_pipeline.fit(x_combined, y_combined)
    return final_pipeline
