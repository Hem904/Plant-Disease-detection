"""GLCM (Gray-Level Co-occurrence Matrix) texture feature extraction.

Texture features are computed on the grayscale, gray-level-quantized
version of the (segmented) leaf region. Disease lesions typically alter
local texture — contrast, smoothness, regularity — more reliably than
raw color alone, which is why GLCM features complement the color-based
K-Means segmentation step.

Aggregation strategy
---------------------
GLCM is inherently direction- and distance-dependent. To get a
**fixed-length, consistent feature vector** regardless of how many
distances/angles are configured, we aggregate as follows for every
property (contrast, dissimilarity, homogeneity, ASM, energy,
correlation):

- ``glcm_{property}_mean``: mean of the property over *all*
  distance/angle combinations — a single robust, largely
  rotation-invariant summary value.
- ``glcm_{property}_d{distance}``: mean of the property over all
  angles, for each configured distance individually — preserves some
  scale-dependent information that the global mean would average away.

This keeps the feature vector's length and names fully determined by
the config (independent of image content), which is required for the
scikit-learn pipeline downstream.
"""

from __future__ import annotations

import logging

import numpy as np
from skimage.feature import graycomatrix, graycoprops

logger = logging.getLogger(__name__)


class FeatureExtractionError(Exception):
    """Raised when GLCM features cannot be computed for an image."""


_VALID_PROPERTIES = {"contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation"}


def _to_grayscale(rgb_image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to grayscale using standard luminance weights."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise FeatureExtractionError(f"Expected an RGB image, got shape {rgb_image.shape}")
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gray = (rgb_image.astype(np.float32) @ weights).astype(np.uint8)
    return gray


def _quantize(gray_image: np.ndarray, levels: int) -> np.ndarray:
    """Reduce an 8-bit grayscale image to ``levels`` gray levels.

    Quantizing before computing the GLCM keeps the co-occurrence
    matrix small (faster, more statistically stable per bin) and
    reduces sensitivity to single-pixel noise.
    """
    if levels < 2 or levels > 256:
        raise FeatureExtractionError(f"gray_levels_reduced must be in [2, 256], got {levels}")
    bin_width = 256 / levels
    quantized = np.floor(gray_image.astype(np.float32) / bin_width).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)
    return quantized


def feature_names(distances: list[int], properties: list[str]) -> list[str]:
    """Return the deterministic, ordered list of feature names produced by ``extract_glcm_features``."""
    names: list[str] = []
    for prop in properties:
        names.append(f"glcm_{prop}_mean")
    for prop in properties:
        for distance in distances:
            names.append(f"glcm_{prop}_d{distance}")
    return names


def extract_glcm_features(
    image: np.ndarray,
    distances: list[int],
    angles_deg: list[int],
    levels: int,
    gray_levels_reduced: int,
    properties: list[str],
    symmetric: bool = True,
    normed: bool = True,
) -> dict[str, float]:
    """Extract a fixed-length GLCM texture feature dictionary from an RGB image.

    Parameters
    ----------
    image:
        HxWx3 uint8 RGB image (typically the segmented leaf region).
    distances:
        Pixel distances at which to compute co-occurrence.
    angles_deg:
        Angles in degrees (converted internally to radians).
    levels:
        Value passed to ``graycomatrix`` as the number of gray levels;
        must match the quantization range (``gray_levels_reduced``)
        rather than the full 0-255 range, or the matrix would be mostly
        empty bins.
    gray_levels_reduced:
        Number of gray levels the image is quantized to before GLCM
        computation.
    properties:
        Which GLCM properties to compute (must be a subset of the
        properties supported by ``skimage.feature.graycoprops``).
    symmetric, normed:
        Passed through to ``graycomatrix``.

    Returns
    -------
    dict[str, float]
        Mapping from deterministic feature name to value. Every valid
        input produces exactly the same set of keys (see
        ``feature_names``).

    Raises
    ------
    FeatureExtractionError
        If the image is invalid, an unsupported property is requested,
        or the resulting features are non-finite (would silently break
        downstream scaling/classification otherwise).
    """
    invalid_properties = set(properties) - _VALID_PROPERTIES
    if invalid_properties:
        raise FeatureExtractionError(f"Unsupported GLCM properties requested: {invalid_properties}")
    if levels != gray_levels_reduced:
        # graycomatrix's `levels` must match the value range produced by quantization,
        # otherwise most matrix bins are empty and properties become unstable.
        logger.debug(
            "Overriding glcm.levels=%d with gray_levels_reduced=%d for matrix construction",
            levels,
            gray_levels_reduced,
        )
        levels = gray_levels_reduced

    gray = _to_grayscale(image)
    quantized = _quantize(gray, gray_levels_reduced)

    angles_rad = [np.deg2rad(a) for a in angles_deg]

    try:
        glcm = graycomatrix(
            quantized,
            distances=distances,
            angles=angles_rad,
            levels=levels,
            symmetric=symmetric,
            normed=normed,
        )
    except Exception as exc:  # re-raise with context rather than swallowing
        raise FeatureExtractionError(f"graycomatrix computation failed: {exc}") from exc

    features: dict[str, float] = {}

    # Global mean across all distance/angle combinations.
    for prop in properties:
        try:
            prop_matrix = graycoprops(glcm, prop)  # shape (n_distances, n_angles)
        except Exception as exc:
            raise FeatureExtractionError(f"graycoprops failed for property '{prop}': {exc}") from exc
        features[f"glcm_{prop}_mean"] = float(np.mean(prop_matrix))

    # Per-distance mean across angles.
    for prop in properties:
        prop_matrix = graycoprops(glcm, prop)  # (n_distances, n_angles)
        for i, distance in enumerate(distances):
            features[f"glcm_{prop}_d{distance}"] = float(np.mean(prop_matrix[i, :]))

    non_finite = {k: v for k, v in features.items() if not np.isfinite(v)}
    if non_finite:
        raise FeatureExtractionError(f"Non-finite GLCM feature values computed: {non_finite}")

    return features
