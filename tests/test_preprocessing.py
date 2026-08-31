"""Tests for plant_disease.preprocessing.image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from plant_disease.preprocessing.image import (
    ImagePreprocessor,
    ImageProcessingError,
    load_image,
    resize_image,
    validate_image,
)


def test_load_image_valid(synthetic_image_path: Path):
    img = load_image(synthetic_image_path)
    assert img.ndim == 3
    assert img.shape[2] == 3
    assert img.dtype == np.uint8


def test_load_image_missing_file(tmp_path: Path):
    with pytest.raises(ImageProcessingError):
        load_image(tmp_path / "does_not_exist.jpg")


def test_load_image_corrupted(corrupted_image_path: Path):
    with pytest.raises(ImageProcessingError):
        load_image(corrupted_image_path)


def test_validate_image_rejects_wrong_channels():
    grayscale_only = np.zeros((10, 10), dtype=np.uint8)
    with pytest.raises(ImageProcessingError):
        validate_image(grayscale_only)


def test_validate_image_rejects_wrong_dtype():
    float_image = np.zeros((10, 10, 3), dtype=np.float32)
    with pytest.raises(ImageProcessingError):
        validate_image(float_image)


def test_resize_image_expected_dimensions(synthetic_rgb_image: np.ndarray):
    resized = resize_image(synthetic_rgb_image, (64, 32))
    assert resized.shape == (32, 64, 3)  # cv2 shape is (height, width, channels)


def test_resize_image_rejects_invalid_size(synthetic_rgb_image: np.ndarray):
    with pytest.raises(ImageProcessingError):
        resize_image(synthetic_rgb_image, (0, 10))


def test_preprocessor_full_pipeline_output_shape(synthetic_image_path: Path):
    preprocessor = ImagePreprocessor(
        image_size=(128, 128),
        gaussian_blur_kernel=5,
        clip_limit=2.0,
        clahe_tile_grid=(8, 8),
    )
    result = preprocessor.process_path(synthetic_image_path)
    assert result.shape == (128, 128, 3)
    assert result.dtype == np.uint8


def test_preprocessor_rejects_even_blur_kernel(synthetic_rgb_image: np.ndarray):
    preprocessor = ImagePreprocessor(
        image_size=(64, 64),
        gaussian_blur_kernel=4,  # invalid: must be odd
        clip_limit=2.0,
        clahe_tile_grid=(8, 8),
    )
    with pytest.raises(ImageProcessingError):
        preprocessor.process(synthetic_rgb_image)
