"""FastAPI application exposing the plant disease classifier.

Run with:
    uvicorn plant_disease.api.main:app --host 0.0.0.0 --port 8000

Swagger UI is automatically available at /docs (FastAPI default).
"""

from __future__ import annotations

import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from plant_disease.config import Config, load_config
from plant_disease.logging_utils import setup_logging
from plant_disease.models.predict import DiseasePredictor, PredictionError

logger = logging.getLogger(__name__)

_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}

# Populated at startup; stays None if no trained model is available yet,
# in which case /predict responds with 503 instead of crashing the app.
_state: dict[str, object] = {"predictor": None, "config": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    config: Config = load_config()
    _state["config"] = config
    try:
        _state["predictor"] = DiseasePredictor(config)
        logger.info("Model loaded successfully; classes=%s", _state["predictor"].label_encoder.classes_.tolist())
    except PredictionError as exc:
        logger.warning("No trained model available at startup: %s", exc)
        _state["predictor"] = None
    yield
    _state["predictor"] = None


app = FastAPI(
    title="Plant Disease Identification API",
    description=(
        "Classical CV/ML pipeline (OpenCV preprocessing, K-Means segmentation, "
        "GLCM texture features, scikit-learn classifier) for plant leaf disease "
        "identification. This is a prototype, not a professional diagnostic tool."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    classes: list[str] | None = None


@app.get("/health", response_model=HealthResponse, tags=["monitoring"])
async def health() -> HealthResponse:
    """Report whether the API is up and whether a trained model is loaded."""
    predictor = _state.get("predictor")
    if predictor is None:
        return HealthResponse(status="degraded", model_loaded=False)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        classes=predictor.label_encoder.classes_.tolist(),
    )


@app.post("/predict", tags=["inference"])
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    """Classify an uploaded leaf image.

    Returns a JSON body with the predicted class, confidence, and
    top-k predictions. Returns 4xx for malformed requests and 503 if
    no trained model is available, without leaking internal stack
    traces to the client.
    """
    predictor: DiseasePredictor | None = _state.get("predictor")  # type: ignore[assignment]
    config: Config | None = _state.get("config")  # type: ignore[assignment]

    if predictor is None or config is None:
        raise HTTPException(
            status_code=503,
            detail="No trained model is available. Train a model with scripts/train.py first.",
        )

    if file.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {sorted(_ALLOWED_CONTENT_TYPES)}",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    max_bytes = config.api.max_upload_mb * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"File exceeds the {config.api.max_upload_mb}MB upload limit."
        )

    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(contents)
            tmp.flush()

            try:
                result = predictor.predict(tmp.name)
            except PredictionError as exc:
                logger.warning("Prediction failed for uploaded file '%s': %s", file.filename, exc)
                raise HTTPException(
                    status_code=422,
                    detail="Could not process the uploaded image (unreadable or invalid image data).",
                ) from exc
    except HTTPException:
        raise
    except Exception:
        # Never leak internal stack traces to API clients; log full details server-side.
        logger.exception("Unexpected error while handling /predict for file '%s'", file.filename)
        raise HTTPException(status_code=500, detail="Internal server error during prediction.") from None

    response_body = {
        "predicted_class": result.predicted_class,
        "confidence": result.confidence,
        "top_predictions": [{"class": name, "probability": prob} for name, prob in result.top_k],
        "disclaimer": (
            "This is an automated agricultural image-classification prototype, not a "
            "professional plant pathology diagnosis. Confidence scores are model "
            "probabilities, not medical or diagnostic certainty."
        ),
    }
    return JSONResponse(content=response_body)
