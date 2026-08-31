"""Tests for plant_disease.features.color."""

from __future__ import annotations

import numpy as np
import pytest

from plant_disease.features.color import (
    ColorFeatureError,
    color_feature_names,
    extract_color_features,
)

COLOR_SPACES = ["HSV", "LAB"]


def test_color_feature_names_deterministic_and_correct_length():
    names_1 = color_feature_names(COLOR_SPACES)
    names_2 = color_feature_names(COLOR_SPACES)
    assert names_1 == names_2
    # 2 color spaces x 3 channels x (mean + std) = 12
    assert len(names_1) == 2 * 3 * 2


def test_color_feature_names_rejects_unsupported_space():
    with pytest.raises(ColorFeatureError):
        color_feature_names(["NOT_A_SPACE"])


def test_extract_color_features_matches_expected_names(synthetic_rgb_image: np.ndarray):
    mask = np.full(synthetic_rgb_image.shape[:2], 255, dtype=np.uint8)
    features = extract_color_features(synthetic_rgb_image, mask, COLOR_SPACES)
    assert set(features.keys()) == set(color_feature_names(COLOR_SPACES))


def test_extract_color_features_values_are_finite(synthetic_rgb_image: np.ndarray):
    mask = np.full(synthetic_rgb_image.shape[:2], 255, dtype=np.uint8)
    features = extract_color_features(synthetic_rgb_image, mask, COLOR_SPACES)
    for name, value in features.items():
        assert np.isfinite(value), f"Feature {name} is not finite: {value}"


def test_extract_color_features_rejects_empty_mask(synthetic_rgb_image: np.ndarray):
    mask = np.zeros(synthetic_rgb_image.shape[:2], dtype=np.uint8)
    with pytest.raises(ColorFeatureError):
        extract_color_features(synthetic_rgb_image, mask, COLOR_SPACES)


def test_extract_color_features_rejects_mismatched_shapes(synthetic_rgb_image: np.ndarray):
    wrong_shape_mask = np.full((10, 10), 255, dtype=np.uint8)
    with pytest.raises(ColorFeatureError):
        extract_color_features(synthetic_rgb_image, wrong_shape_mask, COLOR_SPACES)


def test_extract_color_features_rejects_non_rgb_input():
    grayscale = np.zeros((32, 32), dtype=np.uint8)
    mask = np.full((32, 32), 255, dtype=np.uint8)
    with pytest.raises(ColorFeatureError):
        extract_color_features(grayscale, mask, COLOR_SPACES)


def test_extract_color_features_only_uses_foreground_pixels():
    # Half the image is bright green (foreground), half is black (background).
    # If the background leaked into the statistics, the green channel mean
    # in RGB would be pulled down substantially toward 0.
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[:, :10] = (40, 200, 40)  # foreground half: bright green
    image[:, 10:] = (0, 0, 0)  # background half: black

    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[:, :10] = 255  # only the green half is foreground

    features = extract_color_features(image, mask, ["RGB"])
    assert features["color_rgb_g_mean"] == pytest.approx(200.0, abs=1e-3)
    assert features["color_rgb_r_mean"] == pytest.approx(40.0, abs=1e-3)


def test_extract_color_features_rejects_unsupported_space(synthetic_rgb_image: np.ndarray):
    mask = np.full(synthetic_rgb_image.shape[:2], 255, dtype=np.uint8)
    with pytest.raises(ColorFeatureError):
        extract_color_features(synthetic_rgb_image, mask, ["NOT_A_SPACE"])
