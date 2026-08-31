"""Model evaluation: metrics computation and structured reporting."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


class EvaluationError(Exception):
    """Raised when evaluation cannot be performed (e.g. empty inputs)."""


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute a full multiclass metrics report.

    Returns a JSON-serializable dictionary containing accuracy,
    macro/weighted precision-recall-F1, the full per-class
    classification report, and the confusion matrix.
    """
    if len(y_true) == 0:
        raise EvaluationError("Cannot compute metrics on an empty evaluation set.")

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "n_samples": int(len(y_true)),
    }


def get_feature_importance(
    pipeline: Pipeline, feature_names: list[str]
) -> dict[str, float] | None:
    """Extract feature importance/coefficients from a fitted pipeline, if supported.

    Returns None (rather than raising) for model types with no
    natural notion of feature importance (e.g. SVM with an RBF
    kernel), since this is expected and not an error.
    """
    classifier = pipeline.named_steps.get("clf")
    if classifier is None:
        return None

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        # For multiclass linear models coef_ is (n_classes, n_features); average abs across classes.
        coef = np.atleast_2d(classifier.coef_)
        importances = np.mean(np.abs(coef), axis=0)
    else:
        return None

    return {name: float(value) for name, value in zip(feature_names, importances)}


def save_metrics(metrics: dict[str, Any], output_path: str | Path) -> None:
    """Save a metrics dictionary as pretty-printed JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Saved metrics to %s", output_path)
