"""End-to-end feature extraction: image path -> preprocessed -> segmented -> feature vector.

This module is the single place where preprocessing, segmentation,
GLCM texture extraction, and color feature extraction are chained
together, so training, evaluation, and prediction all build features
identically.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from plant_disease.config import Config
from plant_disease.features.color import ColorFeatureError, color_feature_names, extract_color_features
from plant_disease.features.texture import FeatureExtractionError, extract_glcm_features, feature_names
from plant_disease.preprocessing.image import ImagePreprocessor, ImageProcessingError
from plant_disease.segmentation.kmeans import SegmentationError, SegmentationResult, segment_leaf

logger = logging.getLogger(__name__)


def build_preprocessor(config: Config) -> ImagePreprocessor:
    """Construct an ImagePreprocessor from the loaded config."""
    return ImagePreprocessor(
        image_size=config.preprocessing.image_size,
        gaussian_blur_kernel=config.preprocessing.gaussian_blur_kernel,
        clip_limit=config.preprocessing.clip_limit,
        clahe_tile_grid=config.preprocessing.clahe_tile_grid,
    )


def extract_features_for_image(
    image_path: str | Path,
    config: Config,
    preprocessor: ImagePreprocessor | None = None,
) -> tuple[dict[str, float], SegmentationResult]:
    """Run the full preprocessing -> segmentation -> GLCM pipeline for one image.

    Returns
    -------
    (features, segmentation_result)
        ``features`` maps feature name to value (see
        ``texture.feature_names`` for the deterministic name set).
        ``segmentation_result`` is returned too so callers (e.g. the
        prediction script) can visualize the segmentation without
        recomputing it.

    Raises
    ------
    ImageProcessingError, SegmentationError, FeatureExtractionError
        Propagated from the underlying steps with context; never
        silently swallowed.
    """
    preprocessor = preprocessor or build_preprocessor(config)

    preprocessed = preprocessor.process_path(image_path)

    segmentation = segment_leaf(
        preprocessed,
        n_clusters=config.segmentation.n_clusters,
        color_space=config.segmentation.color_space,
        seed=config.seed,
        n_init=config.segmentation.kmeans_n_init,
        max_iter=config.segmentation.kmeans_max_iter,
        morphology_kernel_size=config.segmentation.morphology_kernel_size,
        morphology_iterations=config.segmentation.morphology_iterations,
    )

    texture_features = extract_glcm_features(
        segmentation.segmented_region,
        distances=config.glcm.distances,
        angles_deg=config.glcm.angles_deg,
        levels=config.glcm.levels,
        gray_levels_reduced=config.glcm.gray_levels_reduced,
        properties=config.glcm.properties,
        symmetric=config.glcm.symmetric,
        normed=config.glcm.normed,
    )
    # Computed on the *preprocessed* image (not the background-zeroed segmented
    # region) with the mask applied internally, so background pixels never bias
    # the color statistics toward black. See features/color.py for rationale.
    color_features = extract_color_features(
        preprocessed,
        segmentation.mask,
        color_spaces=config.color.color_spaces,
    )

    features = {**texture_features, **color_features}
    return features, segmentation


def build_feature_dataframe(
    df: pd.DataFrame,
    config: Config,
    path_col: str = "path",
    label_col: str = "label",
) -> pd.DataFrame:
    """Build a feature DataFrame from a (path, label) DataFrame.

    Images that fail preprocessing/segmentation/feature extraction are
    logged and skipped (with the error message recorded), rather than
    crashing the whole batch or silently disappearing without a trace.

    The returned DataFrame contains ``path``, ``label``, and one column
    per GLCM feature. Paths are kept only for traceability/debugging —
    ``get_feature_columns`` excludes them so they are never used as
    model input.
    """
    preprocessor = build_preprocessor(config)
    expected_columns = get_feature_columns(config)

    rows: list[dict] = []
    failures = 0

    for _, row in df.iterrows():
        path = row[path_col]
        label = row[label_col]
        try:
            features, _ = extract_features_for_image(path, config, preprocessor)
        except (ImageProcessingError, SegmentationError, FeatureExtractionError, ColorFeatureError) as exc:
            logger.warning("Skipping image due to feature extraction failure: %s (%s)", path, exc)
            failures += 1
            continue

        record = {"path": path, "label": label}
        record.update(features)
        rows.append(record)

    if failures:
        logger.warning("Feature extraction failed for %d/%d images.", failures, len(df))

    if not rows:
        raise FeatureExtractionError("Feature extraction failed for every image in the provided set.")

    feature_df = pd.DataFrame(rows)
    # Guarantee deterministic column order regardless of dict insertion order.
    ordered_columns = ["path", "label"] + expected_columns
    feature_df = feature_df[ordered_columns]
    return feature_df


def get_feature_columns(config: Config) -> list[str]:
    """Return the ordered list of feature column names (excludes path/label).

    Order is deterministic: all GLCM texture features first, then all
    color features. Changing this order (or the feature set) changes
    what a previously trained model expects, so any change here
    requires re-running scripts/prepare_data.py and scripts/train.py.
    """
    return feature_names(config.glcm.distances, config.glcm.properties) + color_feature_names(
        config.color.color_spaces
    )
