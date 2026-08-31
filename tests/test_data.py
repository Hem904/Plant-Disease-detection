"""Tests for plant_disease.data.loader and plant_disease.data.splitter."""

from __future__ import annotations

from pathlib import Path

import pytest

from plant_disease.data.loader import DatasetError, class_distribution, discover_dataset, samples_to_dataframe
from plant_disease.data.splitter import SplitError, split_dataset


def test_discover_dataset_finds_valid_images_and_skips_corrupted(synthetic_dataset_dir: Path):
    samples = discover_dataset(synthetic_dataset_dir, [".jpg", ".jpeg", ".png"], min_images_per_class=5)
    # 8 valid images per class x 3 classes; the corrupted.jpg per class must be excluded.
    assert len(samples) == 24
    labels = {s.label for s in samples}
    assert labels == {"Healthy", "Disease_A", "Disease_B"}


def test_discover_dataset_drops_small_classes(tmp_path: Path):
    import cv2
    import numpy as np

    raw_dir = tmp_path / "raw"
    big_dir = raw_dir / "BigClass"
    big_dir.mkdir(parents=True)
    small_dir = raw_dir / "TinyClass"
    small_dir.mkdir(parents=True)

    for i in range(10):
        img = (np.random.rand(32, 32, 3) * 255).astype(np.uint8)
        cv2.imwrite(str(big_dir / f"{i}.jpg"), img)
    for i in range(2):  # below min_images_per_class
        img = (np.random.rand(32, 32, 3) * 255).astype(np.uint8)
        cv2.imwrite(str(small_dir / f"{i}.jpg"), img)

    samples = discover_dataset(raw_dir, [".jpg"], min_images_per_class=5)
    labels = {s.label for s in samples}
    assert labels == {"BigClass"}


def test_discover_dataset_missing_directory_raises(tmp_path: Path):
    with pytest.raises(DatasetError):
        discover_dataset(tmp_path / "does_not_exist", [".jpg"], min_images_per_class=5)


def test_discover_dataset_no_class_subdirs_raises(tmp_path: Path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(DatasetError):
        discover_dataset(empty_dir, [".jpg"], min_images_per_class=5)


def test_class_distribution_reports_correct_counts(synthetic_dataset_dir: Path):
    samples = discover_dataset(synthetic_dataset_dir, [".jpg"], min_images_per_class=5)
    dist = class_distribution(samples)
    assert set(dist["class"]) == {"Healthy", "Disease_A", "Disease_B"}
    assert dist["count"].sum() == len(samples)
    assert abs(dist["proportion"].sum() - 1.0) < 1e-9


def test_split_dataset_produces_correct_proportions(synthetic_dataset_dir: Path):
    samples = discover_dataset(synthetic_dataset_dir, [".jpg"], min_images_per_class=5)
    df = samples_to_dataframe(samples)
    train_df, val_df, test_df = split_dataset(df, test_size=0.25, val_size=0.25, seed=42)

    total = len(train_df) + len(val_df) + len(test_df)
    assert total == len(df)
    # No overlap between splits.
    train_paths = set(train_df["path"])
    val_paths = set(val_df["path"])
    test_paths = set(test_df["path"])
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)


def test_split_dataset_is_deterministic(synthetic_dataset_dir: Path):
    samples = discover_dataset(synthetic_dataset_dir, [".jpg"], min_images_per_class=5)
    df = samples_to_dataframe(samples)
    split_a = split_dataset(df, test_size=0.2, val_size=0.2, seed=123)
    split_b = split_dataset(df, test_size=0.2, val_size=0.2, seed=123)
    for a, b in zip(split_a, split_b):
        assert list(a["path"]) == list(b["path"])


def test_split_dataset_rejects_invalid_fractions(synthetic_dataset_dir: Path):
    samples = discover_dataset(synthetic_dataset_dir, [".jpg"], min_images_per_class=5)
    df = samples_to_dataframe(samples)
    with pytest.raises(SplitError):
        split_dataset(df, test_size=1.5, val_size=0.2, seed=42)
