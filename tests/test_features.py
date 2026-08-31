"""Tests for plant_disease.features.texture and plant_disease.features.pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plant_disease.features.pipeline import build_feature_dataframe, get_feature_columns
from plant_disease.features.texture import (
    FeatureExtractionError,
    extract_glcm_features,
    feature_names,
)


DISTANCES = [1, 2]
ANGLES = [0, 90]
PROPERTIES = ["contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation"]


def test_feature_vector_exists_and_has_expected_dimensions(synthetic_rgb_image: np.ndarray):
    features = extract_glcm_features(
        synthetic_rgb_image,
        distances=DISTANCES,
        angles_deg=ANGLES,
        levels=32,
        gray_levels_reduced=32,
        properties=PROPERTIES,
    )
    expected_names = feature_names(DISTANCES, PROPERTIES)
    assert set(features.keys()) == set(expected_names)
    assert len(features) == len(PROPERTIES) * (1 + len(DISTANCES))


def test_feature_values_are_finite(synthetic_rgb_image: np.ndarray):
    features = extract_glcm_features(
        synthetic_rgb_image,
        distances=DISTANCES,
        angles_deg=ANGLES,
        levels=32,
        gray_levels_reduced=32,
        properties=PROPERTIES,
    )
    for name, value in features.items():
        assert np.isfinite(value), f"Feature {name} is not finite: {value}"


def test_extract_glcm_features_rejects_unknown_property(synthetic_rgb_image: np.ndarray):
    with pytest.raises(FeatureExtractionError):
        extract_glcm_features(
            synthetic_rgb_image,
            distances=DISTANCES,
            angles_deg=ANGLES,
            levels=32,
            gray_levels_reduced=32,
            properties=["not_a_real_property"],
        )


def test_extract_glcm_features_rejects_non_rgb_input():
    grayscale = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(FeatureExtractionError):
        extract_glcm_features(
            grayscale,
            distances=DISTANCES,
            angles_deg=ANGLES,
            levels=32,
            gray_levels_reduced=32,
            properties=PROPERTIES,
        )


def test_feature_names_are_deterministic():
    names_1 = feature_names(DISTANCES, PROPERTIES)
    names_2 = feature_names(DISTANCES, PROPERTIES)
    assert names_1 == names_2


def test_build_feature_dataframe_end_to_end(config, tmp_path: Path):
    import cv2

    rng = np.random.RandomState(2)
    rows = []
    for cls, color in [("Healthy", (40, 150, 40)), ("Disease_A", (150, 90, 40))]:
        class_dir = tmp_path / cls
        class_dir.mkdir()
        for i in range(3):
            img = np.full((64, 64, 3), color, dtype=np.int16)
            noise = (rng.randn(64, 64, 3) * 8).astype(np.int16)
            img = np.clip(img + noise, 0, 255).astype(np.uint8)
            path = class_dir / f"{i}.jpg"
            cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            rows.append({"path": str(path), "label": cls})

    df = pd.DataFrame(rows)
    feature_df = build_feature_dataframe(df, config)

    assert len(feature_df) == len(df)
    assert list(feature_df.columns[:2]) == ["path", "label"]
    assert list(feature_df.columns[2:]) == get_feature_columns(config)
    assert feature_df[get_feature_columns(config)].notna().all().all()


def test_build_feature_dataframe_skips_corrupted_images(config, tmp_path: Path):
    import cv2

    class_dir = tmp_path / "Healthy"
    class_dir.mkdir()
    good_path = class_dir / "good.jpg"
    img = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    cv2.imwrite(str(good_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    bad_path = class_dir / "bad.jpg"
    bad_path.write_bytes(b"not an image")

    df = pd.DataFrame(
        [
            {"path": str(good_path), "label": "Healthy"},
            {"path": str(bad_path), "label": "Healthy"},
        ]
    )
    feature_df = build_feature_dataframe(df, config)
    assert len(feature_df) == 1
    assert feature_df.iloc[0]["path"] == str(good_path)
