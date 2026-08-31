"""OpenCV-based image preprocessing pipeline.

Each step below exists for a specific, documented reason rather than
being applied "just in case":

1. **Loading + validation** — fail loudly and early on unreadable files
   instead of letting ``None`` propagate into array operations.
2. **Resizing** — K-Means and GLCM extraction both need a fixed
   resolution so runtime and feature dimensionality stay predictable
   regardless of the source photo's size.
3. **Gaussian blur (noise reduction)** — camera sensor noise and JPEG
   compression artifacts create spurious high-frequency texture that
   would otherwise contaminate the GLCM texture features, which are
   sensitive to exactly this kind of noise.
4. **CLAHE illumination normalization** — outdoor leaf photos are taken
   under wildly different lighting; CLAHE (applied on the luminance
   channel) equalizes local contrast so segmentation thresholds and
   texture statistics are less dependent on capture conditions.
5. **Color-space conversion** — OpenCV loads images as BGR; the rest of
   the pipeline (matplotlib visualization, LAB-space segmentation)
   expects RGB or LAB explicitly, so conversions are centralized here
   instead of being repeated ad hoc.
6. **Normalization** — pixel values are scaled to [0, 1] for any
   downstream step that assumes float input (e.g. consistent GLCM
   quantization), avoiding uint8/float mismatches.

Preprocessing must not depend on any statistic computed across the
whole dataset (e.g. no dataset-wide mean subtraction), which would
constitute data leakage between train/val/test.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class ImageProcessingError(Exception):
    """Raised when an image cannot be loaded or processed."""


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from disk as an RGB uint8 array.

    Raises
    ------
    ImageProcessingError
        If the file does not exist or cannot be decoded.
    """
    path = Path(path)
    if not path.exists():
        raise ImageProcessingError(f"Image file does not exist: {path}")

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ImageProcessingError(f"Failed to decode image (corrupted or unsupported): {path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def validate_image(image: np.ndarray) -> None:
    """Validate basic invariants of an in-memory image array.

    Raises
    ------
    ImageProcessingError
        If the image is empty, not 3-channel, or has an invalid dtype/shape.
    """
    if image is None or image.size == 0:
        raise ImageProcessingError("Image is empty or None.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ImageProcessingError(f"Expected a 3-channel image, got shape {image.shape}.")
    if image.dtype != np.uint8:
        raise ImageProcessingError(f"Expected uint8 image, got dtype {image.dtype}.")


def resize_image(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize an image to ``(width, height)`` using area interpolation.

    Area interpolation (``cv2.INTER_AREA``) is used because it gives
    better results than linear/cubic interpolation when shrinking
    images, which is the common case here (source photos are typically
    larger than the working resolution).
    """
    width, height = size
    if width <= 0 or height <= 0:
        raise ImageProcessingError(f"Invalid target size: {size}")
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def denoise_image(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Apply Gaussian blur to reduce sensor/JPEG noise before texture analysis."""
    if kernel_size % 2 == 0 or kernel_size < 1:
        raise ImageProcessingError(f"gaussian_blur_kernel must be a positive odd integer, got {kernel_size}")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=0)


def normalize_illumination(image: np.ndarray, clip_limit: float, tile_grid: tuple[int, int]) -> np.ndarray:
    """Apply CLAHE on the L channel (LAB space) to reduce lighting variation.

    Operating only on luminance (not the color channels) preserves the
    color information that later informs K-Means segmentation, while
    still flattening harsh shadows/highlights.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid))
    l_equalized = clahe.apply(l_channel)
    lab_equalized = cv2.merge((l_equalized, a_channel, b_channel))
    return cv2.cvtColor(lab_equalized, cv2.COLOR_LAB2RGB)


def to_float_normalized(image: np.ndarray) -> np.ndarray:
    """Scale a uint8 [0, 255] image to float32 [0, 1]."""
    return image.astype(np.float32) / 255.0


class ImagePreprocessor:
    """Reusable preprocessing pipeline configured once, applied to many images.

    Encapsulating the steps here avoids duplicating preprocessing logic
    across training, evaluation, prediction, and the API — every code
    path calls the same ``process`` method.
    """

    def __init__(
        self,
        image_size: tuple[int, int],
        gaussian_blur_kernel: int,
        clip_limit: float,
        clahe_tile_grid: tuple[int, int],
    ) -> None:
        self.image_size = image_size
        self.gaussian_blur_kernel = gaussian_blur_kernel
        self.clip_limit = clip_limit
        self.clahe_tile_grid = clahe_tile_grid

    def process(self, image: np.ndarray) -> np.ndarray:
        """Run the full preprocessing pipeline on an already-loaded RGB image.

        Returns a uint8 RGB image at the configured resolution, denoised
        and illumination-normalized. (Float normalization is left to
        callers that need it, since segmentation/GLCM code expects
        uint8 input.)
        """
        validate_image(image)
        resized = resize_image(image, self.image_size)
        denoised = denoise_image(resized, self.gaussian_blur_kernel)
        normalized = normalize_illumination(denoised, self.clip_limit, self.clahe_tile_grid)
        return normalized

    def process_path(self, path: str | Path) -> np.ndarray:
        """Load an image from disk and run the full preprocessing pipeline."""
        image = load_image(path)
        return self.process(image)
