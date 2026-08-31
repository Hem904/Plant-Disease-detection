#!/usr/bin/env python3
"""Train and select the best classical ML model on cached GLCM features.

Requires ``python scripts/prepare_data.py`` to have been run first, so
that ``data/processed/{train,val}_features.csv`` exist.

Usage
-----
    python scripts/train.py
    python scripts/train.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from plant_disease.config import Config, load_config
from plant_disease.features.pipeline import get_feature_columns
from plant_disease.logging_utils import setup_logging
from plant_disease.models.evaluate import get_feature_importance
from plant_disease.models.train import TrainingError, refit_on_combined, select_best_model
from plant_disease.visualization.plots import plot_feature_importance, plot_model_comparison

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and select the best plant disease classifier.")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml", help="Path to the YAML config file."
    )
    return parser.parse_args()


def _load_processed_split(processed_dir: Path, split_name: str) -> pd.DataFrame:
    path = processed_dir / f"{split_name}_features.csv"
    if not path.exists():
        raise TrainingError(
            f"Missing processed features file: {path}. Run `python scripts/prepare_data.py` first."
        )
    return pd.read_csv(path)


def _set_global_seeds(seed: int) -> None:
    np.random.seed(seed)


def main() -> None:
    setup_logging()
    args = parse_args()
    config: Config = load_config(args.config)
    paths = config.resolved_paths
    paths.ensure_dirs()

    _set_global_seeds(config.seed)

    train_df = _load_processed_split(paths.processed_data_dir, "train")
    val_df = _load_processed_split(paths.processed_data_dir, "val")
    feature_columns = get_feature_columns(config)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df["label"])

    unseen_val_labels = set(val_df["label"]) - set(label_encoder.classes_)
    if unseen_val_labels:
        raise TrainingError(
            f"Validation set contains labels not seen in training: {unseen_val_labels}. "
            "This usually means a class has too few samples to appear in every split."
        )
    y_val = label_encoder.transform(val_df["label"])

    x_train = train_df[feature_columns].to_numpy()
    x_val = val_df[feature_columns].to_numpy()

    logger.info(
        "Training on %d samples, validating on %d samples, %d classes: %s",
        len(x_train),
        len(x_val),
        len(label_encoder.classes_),
        list(label_encoder.classes_),
    )

    results, best_result = select_best_model(x_train, y_train, x_val, y_val, config)

    plot_model_comparison(
        model_names=[r.name for r in results],
        macro_f1_scores=[r.val_macro_f1 for r in results],
        output_path=paths.figures_dir / "model_comparison.png",
    )

    final_pipeline = refit_on_combined(best_result, x_train, y_train, x_val, y_val, config.seed)

    importance = get_feature_importance(final_pipeline, feature_columns)
    if importance is not None:
        plot_feature_importance(importance, paths.figures_dir / "feature_importance.png")
    else:
        logger.info("Selected model '%s' does not expose feature importances.", best_result.name)

    joblib.dump(final_pipeline, paths.model_path)
    joblib.dump(label_encoder, paths.label_encoder_path)

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model": best_result.name,
        "selected_model_params": best_result.best_params,
        "validation_macro_f1": best_result.val_macro_f1,
        "validation_accuracy": best_result.val_accuracy,
        "cv_folds": config.training.cv_folds,
        "cv_scoring": config.training.scoring,
        "class_names": label_encoder.classes_.tolist(),
        "feature_columns": feature_columns,
        "n_train_samples": int(len(x_train)),
        "n_val_samples": int(len(x_val)),
        "seed": config.seed,
        "model_comparison": [
            {
                "name": r.name,
                "cv_mean_score": r.cv_mean_score,
                "cv_std_score": r.cv_std_score,
                "val_macro_f1": r.val_macro_f1,
                "val_accuracy": r.val_accuracy,
                "best_params": r.best_params,
            }
            for r in results
        ],
    }
    with open(paths.metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    logger.info("Saved trained pipeline to %s", paths.model_path)
    logger.info("Saved label encoder to %s", paths.label_encoder_path)
    logger.info("Saved training metadata to %s", paths.metadata_path)
    logger.info(
        "Selected model: %s | validation macro F1 = %.4f | validation accuracy = %.4f",
        best_result.name,
        best_result.val_macro_f1,
        best_result.val_accuracy,
    )


if __name__ == "__main__":
    main()
