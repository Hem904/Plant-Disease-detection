#!/usr/bin/env python3
"""Download the real PlantVillage dataset from Kaggle into data/raw/.

Requires the optional `kagglehub` dependency and a configured Kaggle
API credential (see https://github.com/Kagglehub/kagglehub#authenticate
or ~/.kaggle/kaggle.json). This script is deliberately kept separate
from the core pipeline dependencies (requirements.txt) since it is
only needed once, to populate data/raw/ before training on real data.

Usage
-----
    pip install kagglehub
    python scripts/download_dataset.py
    python scripts/download_dataset.py --config configs/config.yaml --overwrite
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from plant_disease.config import load_config
from plant_disease.logging_utils import setup_logging

logger = logging.getLogger(__name__)

_KAGGLE_DATASET = "abdallahalidev/plantvillage-dataset"


class DatasetDownloadError(Exception):
    """Raised when the Kaggle dataset cannot be downloaded or has an unexpected layout."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the PlantVillage dataset from Kaggle into data/raw/."
    )
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml", help="Path to the YAML config file."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=_KAGGLE_DATASET,
        help=f"Kaggle dataset identifier (default: {_KAGGLE_DATASET}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-copy class folders even if they already exist in data/raw/.",
    )
    return parser.parse_args()


def _find_color_subdir(cache_path: Path) -> Path:
    """Locate the 'color' subfolder inside the downloaded Kaggle cache.

    The PlantVillage Kaggle mirror nests the color images under
    ``plantvillage dataset/color/`` at the time of writing, but Kaggle
    dataset layouts have changed before, so we search a couple of
    known/likely locations rather than assuming just one.
    """
    candidates = [
        cache_path / "plantvillage dataset" / "color",
        cache_path / "color",
    ]
    # Fall back to searching one level deep for a directory literally named "color".
    if cache_path.exists():
        candidates.extend(p for p in cache_path.glob("*/color") if p.is_dir())

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate

    raise DatasetDownloadError(
        f"Could not find a 'color' subdirectory under {cache_path}. "
        "The Kaggle dataset layout may have changed; inspect the cache path manually."
    )


def main() -> None:
    setup_logging()
    args = parse_args()

    try:
        import kagglehub
    except ImportError as exc:
        raise DatasetDownloadError(
            "The optional 'kagglehub' package is not installed. Install it with: pip install kagglehub"
        ) from exc

    config = load_config(args.config)
    target_dir = config.resolved_paths.raw_data_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading Kaggle dataset '%s'...", args.dataset)
    try:
        cache_path = Path(kagglehub.dataset_download(args.dataset))
    except Exception as exc:
        raise DatasetDownloadError(
            f"kagglehub failed to download '{args.dataset}': {exc}. "
            "Check your Kaggle API credentials (~/.kaggle/kaggle.json) and network access."
        ) from exc
    logger.info("Downloaded to cache: %s", cache_path)

    source_dir = _find_color_subdir(cache_path)
    logger.info("Using source directory: %s", source_dir)
    logger.info("Copying class folders into %s ...", target_dir)

    copied, skipped = 0, 0
    for item in sorted(source_dir.iterdir()):
        if not item.is_dir():
            continue
        dest = target_dir / item.name
        if dest.exists():
            if args.overwrite:
                shutil.rmtree(dest)
            else:
                logger.info("  Skipped: %s (already exists; pass --overwrite to replace)", item.name)
                skipped += 1
                continue
        shutil.copytree(item, dest)
        logger.info("  Copied: %s", item.name)
        copied += 1

    logger.info(
        "Done. Copied %d class folder(s), skipped %d. Dataset ready at %s", copied, skipped, target_dir
    )
    logger.info("Next steps: python scripts/prepare_data.py && python scripts/train.py")


if __name__ == "__main__":
    main()
