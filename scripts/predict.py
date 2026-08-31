#!/usr/bin/env python3
"""Classify a single leaf image with the trained model.

Usage
-----
    python scripts/predict.py --image path/to/image.jpg
    python scripts/predict.py --image path/to/image.jpg --top-k 5 --save-visualization
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from plant_disease.config import load_config
from plant_disease.logging_utils import setup_logging
from plant_disease.models.predict import DiseasePredictor, PredictionError
from plant_disease.visualization.plots import plot_segmentation_result

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify a leaf image for disease.")
    parser.add_argument("--image", type=str, required=True, help="Path to the leaf image.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file.")
    parser.add_argument("--top-k", type=int, default=None, help="Number of top predictions to show.")
    parser.add_argument(
        "--save-visualization",
        action="store_true",
        help="Save a segmentation visualization figure to outputs/figures/.",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    config = load_config(args.config)

    try:
        predictor = DiseasePredictor(config)
        result = predictor.predict(args.image, top_k=args.top_k)
    except PredictionError as exc:
        logger.error("Prediction failed: %s", exc)
        sys.exit(1)

    output = {
        "image": args.image,
        "predicted_class": result.predicted_class,
        "confidence": result.confidence,
        "top_k_predictions": [
            {"class": name, "probability": prob} for name, prob in result.top_k
        ],
        "features": result.features,
        "disclaimer": (
            "This is an automated agricultural image-classification prototype, "
            "not a professional plant pathology diagnosis. Confidence scores are "
            "model probabilities, not medical or diagnostic certainty."
        ),
    }
    print(json.dumps(output, indent=2))

    if args.save_visualization:
        paths = config.resolved_paths
        paths.ensure_dirs()
        image_stem = Path(args.image).stem
        out_path = paths.figures_dir / f"prediction_{image_stem}_segmentation.png"
        plot_segmentation_result(result.segmentation, out_path)
        logger.info("Saved segmentation visualization to %s", out_path)


if __name__ == "__main__":
    main()
