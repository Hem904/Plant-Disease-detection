"""Tests for the FastAPI application.

These tests exercise the real app but swap in a fake DiseasePredictor
via monkeypatching the module-level state, so they never depend on a
real trained model file existing on disk.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from plant_disease.api import main as api_main
from plant_disease.models.predict import PredictionError, PredictionResult
from plant_disease.segmentation.kmeans import segment_leaf


class _FakeLabelEncoder:
    classes_ = np.array(["Healthy", "Disease_A"])


class _FakePredictor:
    """A stand-in for DiseasePredictor that avoids needing a real trained model."""

    def __init__(self):
        self.label_encoder = _FakeLabelEncoder()

    def predict(self, image_path, top_k=None):
        img = (np.random.rand(32, 32, 3) * 255).astype(np.uint8)
        segmentation = segment_leaf(img, n_clusters=3, color_space="LAB", seed=42)
        return PredictionResult(
            predicted_class="Healthy",
            confidence=0.95,
            top_k=[("Healthy", 0.95), ("Disease_A", 0.05)],
            features={"glcm_contrast_mean": 1.23},
            segmentation=segmentation,
        )


@pytest.fixture
def client_with_fake_model(monkeypatch):
    """A TestClient where the model is a fake (loaded), used for happy-path tests.

    The app's lifespan handler instantiates DiseasePredictor itself, so we
    monkeypatch that constructor (rather than poking _state directly) to
    guarantee the fake predictor survives the lifespan startup logic.
    """
    monkeypatch.setattr(api_main, "DiseasePredictor", lambda config: _FakePredictor())
    with TestClient(api_main.app) as client:
        yield client


@pytest.fixture
def client_without_model(monkeypatch):
    """A TestClient where no model is loaded, to test the degraded/503 path."""

    def _raise_no_model(config):
        raise PredictionError("No trained model found (simulated for test).")

    monkeypatch.setattr(api_main, "DiseasePredictor", _raise_no_model)
    with TestClient(api_main.app) as client:
        yield client


def _make_jpeg_bytes() -> bytes:
    img = (np.random.rand(32, 32, 3) * 255).astype(np.uint8)
    success, buffer = cv2.imencode(".jpg", img)
    assert success
    return buffer.tobytes()


def test_health_reports_model_loaded(client_with_fake_model: TestClient):
    response = client_with_fake_model.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert "Healthy" in body["classes"]


def test_health_reports_degraded_without_model(client_without_model: TestClient):
    response = client_without_model.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["model_loaded"] is False


def test_predict_rejects_invalid_file_type(client_with_fake_model: TestClient):
    response = client_with_fake_model.post(
        "/predict", files={"file": ("test.txt", b"not an image", "text/plain")}
    )
    assert response.status_code == 415


def test_predict_rejects_empty_file(client_with_fake_model: TestClient):
    response = client_with_fake_model.post(
        "/predict", files={"file": ("empty.jpg", b"", "image/jpeg")}
    )
    assert response.status_code == 400


def test_predict_returns_503_without_model(client_without_model: TestClient):
    jpeg_bytes = _make_jpeg_bytes()
    response = client_without_model.post(
        "/predict", files={"file": ("leaf.jpg", jpeg_bytes, "image/jpeg")}
    )
    assert response.status_code == 503


def test_predict_succeeds_with_valid_image(client_with_fake_model: TestClient):
    jpeg_bytes = _make_jpeg_bytes()
    response = client_with_fake_model.post(
        "/predict", files={"file": ("leaf.jpg", jpeg_bytes, "image/jpeg")}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] == "Healthy"
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["top_predictions"]) == 2
    assert "disclaimer" in body
