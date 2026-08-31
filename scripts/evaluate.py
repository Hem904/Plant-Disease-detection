#!/usr/bin/env python3
"""Final evaluation of the trained model on the held-out test set.

This script is the *only* place the test set is used, and only after
training/model-selection (scripts/train.py) is complete.

Usage
-----
    python scripts/evaluate.py
    python scripts/evaluate.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from plant_disease.config import Config, load_config
from plant_disease.features.pipeline import get_feature_columns
from plant_disease.logging_utils import setup_logging
from plant_disease.models.evaluate import EvaluationError, compute_metrics, save_metrics
from plant_disease.visualization.plots import plot_confusion_matrix

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the trained model on the test set.")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml", help="Path to the YAML config file."
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    config: Config = load_config(args.config)
    paths = config.resolved_paths

    test_path = paths.processed_data_dir / "test_features.csv"
    if not test_path.exists():
        raise EvaluationError(
            f"Missing processed test features: {test_path}. Run `python scripts/prepare_data.py` first."
        )
    if not paths.model_path.exists() or not paths.label_encoder_path.exists():
        raise EvaluationError("No trained model found. Run `python scripts/train.py` first.")

    test_df = pd.read_csv(test_path)
    pipeline = joblib.load(paths.model_path)
    label_encoder = joblib.load(paths.label_encoder_path)
    feature_columns = get_feature_columns(config)

    unseen_test_labels = set(test_df["label"]) - set(label_encoder.classes_)
    if unseen_test_labels:
        raise EvaluationError(f"Test set contains labels never seen during training: {unseen_test_labels}")

    x_test = test_df[feature_columns].to_numpy()
    y_test = label_encoder.transform(test_df["label"])

    y_pred = pipeline.predict(x_test)
    class_names = label_encoder.classes_.tolist()

    metrics = compute_metrics(y_test, y_pred, class_names)
    save_metrics(metrics, paths.metrics_dir / "test_metrics.json")

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        paths.figures_dir / "confusion_matrix.png",
        title="Test Set Confusion Matrix",
    )

    logger.info("=" * 60)
    logger.info("FINAL TEST SET RESULTS (n=%d)", metrics["n_samples"])
    logger.info("Accuracy:         %.4f", metrics["accuracy"])
    logger.info("Macro F1:         %.4f", metrics["macro_f1"])
    logger.info("Weighted F1:      %.4f", metrics["weighted_f1"])
    logger.info("Macro Precision:  %.4f", metrics["macro_precision"])
    logger.info("Macro Recall:     %.4f", metrics["macro_recall"])
    logger.info("=" * 60)
    for class_name in class_names:
        class_report = metrics["classification_report"][class_name]
        logger.info(
            "  %-20s precision=%.3f recall=%.3f f1=%.3f support=%d",
            class_name,
            class_report["precision"],
            class_report["recall"],
            class_report["f1-score"],
            class_report["support"],
        )


if __name__ == "__main__":
    main()
