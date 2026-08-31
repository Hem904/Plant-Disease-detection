"""Inference: load a trained pipeline and classify new leaf images."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from plant_disease.config import Config
from plant_disease.features.pipeline import build_preprocessor, extract_features_for_image, get_feature_columns
from plant_disease.segmentation.kmeans import SegmentationResult

logger = logging.getLogger(__name__)


class PredictionError(Exception):
    """Raised when a trained model is missing or inference fails."""


@dataclass
class PredictionResult:
    predicted_class: str
    confidence: float | None
    top_k: list[tuple[str, float]]
    features: dict[str, float]
    segmentation: SegmentationResult


class DiseasePredictor:
    """Loads the persisted pipeline + label encoder once and serves predictions.

    Loading the whole (scaler + classifier) pipeline — not just the
    raw classifier — guarantees inference-time feature scaling exactly
    matches what was fitted during training.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        paths = config.resolved_paths

        if not paths.model_path.exists():
            raise PredictionError(
                f"No trained model found at {paths.model_path}. Run scripts/train.py first."
            )
        if not paths.label_encoder_path.exists():
            raise PredictionError(
                f"No label encoder found at {paths.label_encoder_path}. Run scripts/train.py first."
            )

        try:
            self.pipeline: Pipeline = joblib.load(paths.model_path)
            self.label_encoder: LabelEncoder = joblib.load(paths.label_encoder_path)
        except Exception as exc:
            raise PredictionError(f"Failed to load trained model artifacts: {exc}") from exc

        self.feature_columns = get_feature_columns(config)
        self.preprocessor = build_preprocessor(config)

        if paths.metadata_path.exists():
            with open(paths.metadata_path, "r", encoding="utf-8") as fh:
                self.metadata = json.load(fh)
        else:
            self.metadata = {}

    def predict(self, image_path: str | Path, top_k: int | None = None) -> PredictionResult:
        """Classify a single image, returning class, confidence, and top-k predictions.

        Raises
        ------
        PredictionError
            Wraps any failure from preprocessing/segmentation/feature
            extraction with context, so API/CLI callers get one
            consistent exception type to handle.
        """
        top_k = top_k or self.config.api.top_k

        try:
            features, segmentation = extract_features_for_image(image_path, self.config, self.preprocessor)
        except Exception as exc:
            raise PredictionError(f"Feature extraction failed for {image_path}: {exc}") from exc

        feature_vector = np.array([[features[col] for col in self.feature_columns]])

        try:
            predicted_encoded = self.pipeline.predict(feature_vector)[0]
        except Exception as exc:
            raise PredictionError(f"Model inference failed: {exc}") from exc

        predicted_class = self.label_encoder.inverse_transform([predicted_encoded])[0]

        confidence: float | None = None
        top_predictions: list[tuple[str, float]] = []

        if hasattr(self.pipeline, "predict_proba"):
            probabilities = self.pipeline.predict_proba(feature_vector)[0]
            class_names = self.label_encoder.inverse_transform(np.arange(len(probabilities)))
            ranked = sorted(zip(class_names, probabilities), key=lambda kv: kv[1], reverse=True)
            top_predictions = [(name, float(prob)) for name, prob in ranked[:top_k]]
            confidence = float(dict(top_predictions).get(predicted_class, ranked[0][1]))
        else:
            top_predictions = [(predicted_class, 1.0)]

        return PredictionResult(
            predicted_class=str(predicted_class),
            confidence=confidence,
            top_k=top_predictions,
            features=features,
            segmentation=segmentation,
        )
