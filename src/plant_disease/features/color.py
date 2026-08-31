"""Color-space statistical features.

GLCM texture features are computed on a grayscale version of the image
and therefore discard all color information. Many PlantVillage-style
diseases are distinguished primarily by *color* change — chlorosis
(yellowing), necrosis (browning/blackening), or pigmented leaf spots —
which grayscale texture alone cannot separate. This module adds
simple, interpretable color statistics computed **only over the
segmented foreground (leaf) pixels**, in configurable color spaces, to
complement (not replace) the GLCM texture features.

Design choice: per-channel mean/std rather than full histograms
-------------------------------------------------------------------
A full per-channel histogram (e.g. 32 bins x 3 channels x N color
spaces) would multiply the feature count considerably relative to the
~39k training rows available, increasing the risk of the classifier
overfitting to noise in high-dimensional space. Mean and standard
deviation per channel is a compact, robust summary that already
captures the dominant color and its within-leaf spread, at a small
fraction of the dimensionality.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class ColorFeatureError(Exception):
    """Raised when color features cannot be computed for an image."""


# Maps a supported color space name to (cv2 conversion code or None, channel names).
_COLOR_SPACE_CONVERSIONS: dict[str, tuple[int | None, tuple[str, str, str]]] = {
    "HSV": (cv2.COLOR_RGB2HSV, ("h", "s", "v")),
    "LAB": (cv2.COLOR_RGB2LAB, ("l", "a", "b")),
    "RGB": (None, ("r", "g", "b")),
}


def color_feature_names(color_spaces: list[str]) -> list[str]:
    """Return the deterministic, ordered list of feature names produced by ``extract_color_features``."""
    names: list[str] = []
    for space in color_spaces:
        if space not in _COLOR_SPACE_CONVERSIONS:
            raise ColorFeatureError(f"Unsupported color space '{space}'. Supported: {list(_COLOR_SPACE_CONVERSIONS)}")
        _, channel_names = _COLOR_SPACE_CONVERSIONS[space]
        for channel in channel_names:
            names.append(f"color_{space.lower()}_{channel}_mean")
        for channel in channel_names:
            names.append(f"color_{space.lower()}_{channel}_std")
    return names


def extract_color_features(
    image: np.ndarray,
    mask: np.ndarray,
    color_spaces: list[str],
) -> dict[str, float]:
    """Compute per-channel mean/std color statistics over foreground pixels only.

    Parameters
    ----------
    image:
        HxWx3 uint8 RGB image. Pass the *preprocessed* image (not a
        background-zeroed segmented image) — the mask is applied here,
        so background pixels are excluded correctly rather than being
        included as artificial black (0,0,0) values that would bias
        the mean/std toward black.
    mask:
        HxW array, nonzero where pixels belong to the foreground
        (leaf) region, e.g. ``SegmentationResult.mask``.
    color_spaces:
        Which color spaces to summarize, e.g. ``["HSV", "LAB"]``.

    Returns
    -------
    dict[str, float]
        Deterministic feature name -> value mapping (see ``color_feature_names``).

    Raises
    ------
    ColorFeatureError
        If shapes are inconsistent, the mask selects zero pixels, an
        unsupported color space is requested, or resulting values are
        non-finite.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ColorFeatureError(f"Expected an RGB image, got shape {image.shape}")
    if image.shape[:2] != mask.shape:
        raise ColorFeatureError(f"Image shape {image.shape[:2]} does not match mask shape {mask.shape}")

    foreground = mask > 0
    if not np.any(foreground):
        raise ColorFeatureError("Mask selects zero foreground pixels; cannot compute color features.")

    features: dict[str, float] = {}
    for space in color_spaces:
        if space not in _COLOR_SPACE_CONVERSIONS:
            raise ColorFeatureError(f"Unsupported color space '{space}'. Supported: {list(_COLOR_SPACE_CONVERSIONS)}")
        conversion, channel_names = _COLOR_SPACE_CONVERSIONS[space]
        working = cv2.cvtColor(image, conversion) if conversion is not None else image
        pixels = working[foreground].astype(np.float32)  # (n_foreground_pixels, 3)

        means = pixels.mean(axis=0)
        stds = pixels.std(axis=0)
        for channel, value in zip(channel_names, means):
            features[f"color_{space.lower()}_{channel}_mean"] = float(value)
        for channel, value in zip(channel_names, stds):
            features[f"color_{space.lower()}_{channel}_std"] = float(value)

    non_finite = {k: v for k, v in features.items() if not np.isfinite(v)}
    if non_finite:
        raise ColorFeatureError(f"Non-finite color feature values computed: {non_finite}")

    return features
