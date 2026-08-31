"""Tests for plant_disease.segmentation.kmeans."""

from __future__ import annotations

import numpy as np
import pytest

from plant_disease.segmentation.kmeans import (
    SegmentationError,
    build_mask,
    clean_mask,
    kmeans_segment,
    segment_leaf,
    select_leaf_cluster,
)


def test_kmeans_segment_returns_valid_labels(synthetic_rgb_image: np.ndarray):
    labels, centers = kmeans_segment(
        synthetic_rgb_image, n_clusters=3, color_space="LAB", seed=42
    )
    assert labels.shape == synthetic_rgb_image.shape[:2]
    assert centers.shape[0] == 3
    assert set(np.unique(labels)).issubset({0, 1, 2})


def test_kmeans_segment_rejects_too_few_clusters(synthetic_rgb_image: np.ndarray):
    with pytest.raises(SegmentationError):
        kmeans_segment(synthetic_rgb_image, n_clusters=1, color_space="LAB", seed=42)


def test_kmeans_segment_rejects_bad_color_space(synthetic_rgb_image: np.ndarray):
    with pytest.raises(SegmentationError):
        kmeans_segment(synthetic_rgb_image, n_clusters=3, color_space="NOT_A_SPACE", seed=42)


def test_select_leaf_cluster_picks_greenest_cluster(synthetic_rgb_image: np.ndarray):
    labels, _ = kmeans_segment(synthetic_rgb_image, n_clusters=3, color_space="LAB", seed=42)
    leaf_cluster = select_leaf_cluster(synthetic_rgb_image, labels, n_clusters=3)
    mask = build_mask(labels, leaf_cluster)
    # The synthetic fixture places a green square roughly in the center;
    # the selected mask should overlap that central region much more than
    # a naive fixed-index (e.g. cluster 0) would guarantee.
    center_region = mask[24:72, 24:72]
    assert center_region.mean() > 200  # mostly 255s in the known leaf region


def test_build_mask_binary_output():
    labels = np.array([[0, 1], [1, 0]])
    mask = build_mask(labels, cluster_index=1)
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask.dtype == np.uint8


def test_clean_mask_output_dimensions_match_input():
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[10:40, 10:40] = 255
    cleaned = clean_mask(mask, kernel_size=3, iterations=1)
    assert cleaned.shape == mask.shape


def test_clean_mask_rejects_invalid_kernel():
    mask = np.zeros((20, 20), dtype=np.uint8)
    with pytest.raises(SegmentationError):
        clean_mask(mask, kernel_size=0, iterations=1)


def test_segment_leaf_end_to_end_shapes(synthetic_rgb_image: np.ndarray):
    result = segment_leaf(
        synthetic_rgb_image,
        n_clusters=3,
        color_space="LAB",
        seed=42,
        morphology_kernel_size=3,
        morphology_iterations=1,
    )
    assert result.mask.shape == synthetic_rgb_image.shape[:2]
    assert result.segmented_region.shape == synthetic_rgb_image.shape
    assert result.labels.shape == synthetic_rgb_image.shape[:2]
    assert 0 <= result.leaf_cluster < 3


def test_segment_leaf_rejects_wrong_shape():
    bad_image = np.zeros((10, 10), dtype=np.uint8)  # missing channel dim
    with pytest.raises(SegmentationError):
        segment_leaf(bad_image, n_clusters=3, color_space="LAB", seed=42)
