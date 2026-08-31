"""K-Means color segmentation for isolating leaf/lesion regions.

Approach
--------
Pixels are clustered in LAB color space (configurable) because LAB
separates lightness from color much better than RGB, which makes
color-based clustering less sensitive to shading gradients across a
leaf's surface.

Cluster selection
------------------
K-Means has no notion of which cluster corresponds to "leaf material"
versus "background" — cluster indices are arbitrary and can change
between runs/images. Instead of assuming cluster 0 (or any fixed
index) is the leaf, we score every cluster by a **measurable greenness
characteristic** computed in the original RGB image:

    greenness = mean(G - (R + B) / 2)

over the pixels assigned to that cluster. The cluster with the highest
greenness score is selected as the foreground/leaf region. This is a
simple, interpretable heuristic — not a learned model — and its
limitations are documented below.

Limitations
-----------
- Fails when the leaf itself is not green: late-stage diseased leaves
  that are mostly brown/yellow/necrotic, or naturally non-green
  cultivars, will not score highest on greenness and may be
  mis-selected as background.
- Fails when the background contains green material (grass, other
  foliage), which can outscore the actual leaf.
- A single global heuristic cannot distinguish "leaf" from "healthy
  leaf tissue" versus "diseased leaf tissue" — it only separates
  plant-like color from everything else.
- Works on a single still image with no depth or texture cues, so it
  can be fooled by color alone (e.g. green backgrounds/props).
For a portfolio project this is an acceptable, explainable simplification;
a production system would likely need a learned segmentation model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)


class SegmentationError(Exception):
    """Raised when segmentation cannot be performed on the given input."""


_COLOR_SPACE_CONVERSIONS = {
    "LAB": cv2.COLOR_RGB2LAB,
    "HSV": cv2.COLOR_RGB2HSV,
    "RGB": None,
}


@dataclass
class SegmentationResult:
    """Container for all segmentation artifacts, useful for visualization."""

    original: np.ndarray
    labels: np.ndarray  # (H, W) int cluster assignment per pixel
    cluster_centers: np.ndarray  # (n_clusters, n_channels) in the clustering color space
    leaf_cluster: int
    mask: np.ndarray  # (H, W) uint8, 255 for leaf pixels, 0 otherwise
    segmented_region: np.ndarray  # original image with background zeroed out


def _greenness_score(rgb_pixels: np.ndarray) -> float:
    """Compute a greenness score for a set of RGB pixels.

    Positive values indicate green-dominant pixels (vegetation-like);
    values near/below zero indicate background, soil, or non-green
    material.
    """
    if rgb_pixels.size == 0:
        return -np.inf
    r = rgb_pixels[:, 0].astype(np.float32)
    g = rgb_pixels[:, 1].astype(np.float32)
    b = rgb_pixels[:, 2].astype(np.float32)
    return float(np.mean(g - (r + b) / 2.0))


def select_leaf_cluster(rgb_image: np.ndarray, labels: np.ndarray, n_clusters: int) -> int:
    """Select the cluster most likely to correspond to leaf material.

    Scores each cluster by mean greenness (see module docstring) in the
    *original* RGB image and returns the index of the highest-scoring
    cluster. This never assumes a fixed cluster index.
    """
    flat_rgb = rgb_image.reshape(-1, 3)
    flat_labels = labels.reshape(-1)

    scores = []
    for cluster_idx in range(n_clusters):
        cluster_pixels = flat_rgb[flat_labels == cluster_idx]
        score = _greenness_score(cluster_pixels)
        scores.append(score)
        logger.debug("Cluster %d greenness score=%.3f (n=%d)", cluster_idx, score, len(cluster_pixels))

    best_cluster = int(np.argmax(scores))
    return best_cluster


def kmeans_segment(
    image: np.ndarray,
    n_clusters: int,
    color_space: str,
    seed: int,
    n_init: int = 10,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Run K-Means pixel clustering on an RGB image.

    Parameters
    ----------
    image:
        HxWx3 uint8 RGB image.
    n_clusters:
        Number of K-Means clusters.
    color_space:
        Color space to cluster in: "LAB", "HSV", or "RGB".
    seed:
        Random seed for deterministic initialization/reproducibility.
    n_init:
        Number of K-Means initializations (best inertia is kept).
    max_iter:
        Maximum K-Means iterations per run.

    Returns
    -------
    (labels, cluster_centers)
        ``labels`` is an (H, W) int array of cluster assignments.
        ``cluster_centers`` is (n_clusters, 3) in the clustering color space.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise SegmentationError(f"Expected HxWx3 image, got shape {image.shape}")
    if n_clusters < 2:
        raise SegmentationError(f"n_clusters must be >= 2, got {n_clusters}")
    if color_space not in _COLOR_SPACE_CONVERSIONS:
        raise SegmentationError(f"Unsupported color_space '{color_space}' for segmentation")

    conversion = _COLOR_SPACE_CONVERSIONS[color_space]
    working_image = cv2.cvtColor(image, conversion) if conversion is not None else image

    h, w, c = working_image.shape
    pixels = working_image.reshape(-1, c).astype(np.float32)

    kmeans = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=n_init,
        max_iter=max_iter,
        random_state=seed,  # deterministic initialization/reproducibility
    )
    flat_labels = kmeans.fit_predict(pixels)
    labels = flat_labels.reshape(h, w)
    return labels, kmeans.cluster_centers_


def build_mask(labels: np.ndarray, cluster_index: int) -> np.ndarray:
    """Build a binary (0/255) uint8 mask for a chosen cluster."""
    mask = np.where(labels == cluster_index, 255, 0).astype(np.uint8)
    return mask


def clean_mask(mask: np.ndarray, kernel_size: int, iterations: int) -> np.ndarray:
    """Apply morphological opening+closing to remove speckle noise from a mask.

    Opening removes small isolated false-positive blobs; closing fills
    small holes inside the leaf region. Both use the same square
    structuring element for simplicity and predictability.
    """
    if kernel_size < 1:
        raise SegmentationError(f"morphology_kernel_size must be >= 1, got {kernel_size}")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    return closed


def apply_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero out background pixels, keeping only the masked (leaf) region."""
    if image.shape[:2] != mask.shape:
        raise SegmentationError(
            f"Image spatial shape {image.shape[:2]} does not match mask shape {mask.shape}"
        )
    return cv2.bitwise_and(image, image, mask=mask)


def segment_leaf(
    image: np.ndarray,
    n_clusters: int,
    color_space: str,
    seed: int,
    n_init: int = 10,
    max_iter: int = 100,
    morphology_kernel_size: int = 5,
    morphology_iterations: int = 1,
) -> SegmentationResult:
    """Run the full segmentation pipeline: cluster, select leaf cluster, clean mask, extract region."""
    labels, centers = kmeans_segment(
        image,
        n_clusters=n_clusters,
        color_space=color_space,
        seed=seed,
        n_init=n_init,
        max_iter=max_iter,
    )
    leaf_cluster = select_leaf_cluster(image, labels, n_clusters)
    raw_mask = build_mask(labels, leaf_cluster)
    mask = clean_mask(raw_mask, morphology_kernel_size, morphology_iterations)

    if np.count_nonzero(mask) == 0:
        logger.warning("Segmentation produced an empty mask; falling back to the full image.")
        mask = np.full(image.shape[:2], 255, dtype=np.uint8)

    segmented_region = apply_mask(image, mask)

    return SegmentationResult(
        original=image,
        labels=labels,
        cluster_centers=centers,
        leaf_cluster=leaf_cluster,
        mask=mask,
        segmented_region=segmented_region,
    )
