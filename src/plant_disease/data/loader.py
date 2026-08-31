"""Dataset discovery.

Discovers a directory-per-class image dataset, validates each image
can actually be decoded, and reports class distribution. Nothing here
hard-codes class names or paths — everything is derived from the
directory structure found at runtime.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import pandas as pd

logger = logging.getLogger(__name__)


class DatasetError(Exception):
    """Raised for structural problems with the dataset (empty, missing, etc.)."""


@dataclass(frozen=True)
class DatasetSample:
    """A single validated (path, label) pair."""

    path: Path
    label: str


def _is_readable_image(path: Path) -> bool:
    """Return True if OpenCV can decode the file as an image.

    ``cv2.imread`` returns ``None`` (rather than raising) for corrupted
    or unsupported files, so we check explicitly instead of letting a
    bad file silently propagate as ``None`` deeper in the pipeline.
    """
    try:
        img = cv2.imread(str(path))
    except cv2.error as exc:  # pragma: no cover - defensive, cv2 rarely raises here
        logger.warning("OpenCV error reading %s: %s", path, exc)
        return False
    if img is None:
        return False
    if img.size == 0:
        return False
    return True


def discover_dataset(
    raw_data_dir: str | Path,
    supported_extensions: list[str],
    min_images_per_class: int = 5,
) -> list[DatasetSample]:
    """Recursively discover images under ``raw_data_dir``.

    Directory layout expected: ``raw_data_dir/<class_name>/*.{jpg,png,...}``.

    Parameters
    ----------
    raw_data_dir:
        Root directory containing one sub-directory per class.
    supported_extensions:
        Allowed file extensions (case-insensitive), e.g. [".jpg", ".png"].
    min_images_per_class:
        Classes with fewer valid images than this are dropped with a
        warning (they cannot be stratified into train/val/test reliably).

    Returns
    -------
    list[DatasetSample]
        Validated samples across all retained classes.

    Raises
    ------
    DatasetError
        If the directory does not exist, contains no class
        sub-directories, or ends up with zero valid samples.
    """
    raw_data_dir = Path(raw_data_dir)
    if not raw_data_dir.exists():
        raise DatasetError(f"Raw data directory does not exist: {raw_data_dir}")

    class_dirs = sorted(d for d in raw_data_dir.iterdir() if d.is_dir())
    if not class_dirs:
        raise DatasetError(
            f"No class sub-directories found in {raw_data_dir}. "
            "Expected structure: data/raw/<class_name>/<image files>"
        )

    extensions = {ext.lower() for ext in supported_extensions}
    samples_by_class: dict[str, list[Path]] = {}
    corrupted_count = 0

    for class_dir in class_dirs:
        class_name = class_dir.name
        candidate_files = [
            p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions
        ]
        valid_files: list[Path] = []
        for path in candidate_files:
            if _is_readable_image(path):
                valid_files.append(path)
            else:
                corrupted_count += 1
                logger.warning("Skipping unreadable/corrupted image: %s", path)

        if len(valid_files) < min_images_per_class:
            logger.warning(
                "Dropping class '%s': only %d valid image(s), below min_images_per_class=%d",
                class_name,
                len(valid_files),
                min_images_per_class,
            )
            continue

        samples_by_class[class_name] = valid_files

    if not samples_by_class:
        raise DatasetError(
            "No classes met the minimum image count after validation. "
            "Check data/raw/ contents and min_images_per_class in config."
        )

    if corrupted_count:
        logger.warning("Total corrupted/unreadable images skipped: %d", corrupted_count)

    samples = [
        DatasetSample(path=path, label=label)
        for label, paths in samples_by_class.items()
        for path in paths
    ]

    logger.info(
        "Discovered %d valid images across %d classes: %s",
        len(samples),
        len(samples_by_class),
        {label: len(paths) for label, paths in samples_by_class.items()},
    )
    return samples


def class_distribution(samples: list[DatasetSample]) -> pd.DataFrame:
    """Return a DataFrame reporting per-class counts and proportions."""
    if not samples:
        raise DatasetError("Cannot compute class distribution on an empty sample list.")

    counts = Counter(s.label for s in samples)
    total = sum(counts.values())
    df = pd.DataFrame(
        {
            "class": list(counts.keys()),
            "count": list(counts.values()),
        }
    )
    df["proportion"] = df["count"] / total
    df = df.sort_values("class").reset_index(drop=True)
    return df


def samples_to_dataframe(samples: list[DatasetSample]) -> pd.DataFrame:
    """Convert discovered samples into a plain DataFrame with columns [path, label]."""
    return pd.DataFrame({"path": [str(s.path) for s in samples], "label": [s.label for s in samples]})
