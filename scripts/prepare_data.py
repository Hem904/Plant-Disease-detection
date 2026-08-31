#!/usr/bin/env python3
"""Discover the raw dataset, split it, extract GLCM features, and cache the result.

Usage
-----
    python scripts/prepare_data.py
    python scripts/prepare_data.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from plant_disease.config import load_config
from plant_disease.data.loader import class_distribution, discover_dataset, samples_to_dataframe
from plant_disease.data.splitter import split_dataset
from plant_disease.features.pipeline import build_feature_dataframe
from plant_disease.logging_utils import setup_logging
from plant_disease.visualization.plots import plot_class_distribution

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the plant disease dataset for training.")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml", help="Path to the YAML config file."
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    config = load_config(args.config)
    paths = config.resolved_paths
    paths.ensure_dirs()

    logger.info("Discovering dataset at %s", paths.raw_data_dir)
    samples = discover_dataset(
        paths.raw_data_dir,
        supported_extensions=config.dataset.supported_extensions,
        min_images_per_class=config.dataset.min_images_per_class,
    )

    distribution = class_distribution(samples)
    logger.info("Class distribution:\n%s", distribution.to_string(index=False))
    plot_class_distribution(distribution, paths.figures_dir / "class_distribution.png")

    df = samples_to_dataframe(samples)
    train_df, val_df, test_df = split_dataset(
        df,
        test_size=config.dataset.test_size,
        val_size=config.dataset.val_size,
        seed=config.seed,
        stratify=config.dataset.stratify,
    )

    logger.info("Extracting features for %d training images...", len(train_df))
    train_features = build_feature_dataframe(train_df, config)
    logger.info("Extracting features for %d validation images...", len(val_df))
    val_features = build_feature_dataframe(val_df, config)
    logger.info("Extracting features for %d test images...", len(test_df))
    test_features = build_feature_dataframe(test_df, config)

    train_features.to_csv(paths.processed_data_dir / "train_features.csv", index=False)
    val_features.to_csv(paths.processed_data_dir / "val_features.csv", index=False)
    test_features.to_csv(paths.processed_data_dir / "test_features.csv", index=False)
    distribution.to_csv(paths.metrics_dir / "class_distribution.csv", index=False)

    logger.info(
        "Saved processed features: train=%d, val=%d, test=%d rows to %s",
        len(train_features),
        len(val_features),
        len(test_features),
        paths.processed_data_dir,
    )


if __name__ == "__main__":
    main()
