"""Tests d'intégration de l'API FastAPI et des métriques Prometheus (Cours 8 & Cours 9)."""

from __future__ import annotations

import joblib
from fastapi.testclient import TestClient

import app.main as api_module
from src.config import MODELS_DIR
from src.model import load_data
from src.train import train_and_save


def _get_loaded_model():
    model_path = MODELS_DIR / "model.joblib"
    if not model_path.exists():
        train_and_save()
    return joblib.load(model_path)


def test_home_endpoint():
    client = TestClient(api_module.app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "ML Inference API" in resp.json()["message"]
    assert "X-Trace-Id" in resp.headers


def test_health_503_when_model_missing(monkeypatch):
    monkeypatch.setattr(api_module, "model", None)
    client = TestClient(api_module.app)
    resp = client.get("/health")
    assert resp.status_code == 503


def test_predict_503_when_model_missing(monkeypatch):
    monkeypatch.setattr(api_module, "model", None)
    X, _ = load_data()
    client = TestClient(api_module.app)
    resp = client.post("/predict", json={"features": [float(v) for v in X[0]]})
    assert resp.status_code == 503


def test_health_and_valid_predict(monkeypatch):
    monkeypatch.setattr(api_module, "model", _get_loaded_model())
    monkeypatch.setattr(api_module, "model_source", "test:local")
    X, _ = load_data()
    client = TestClient(api_module.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    pred = client.post("/predict", json={"features": [float(v) for v in X[0]]})
    assert pred.status_code == 200
    body = pred.json()
    assert body["prediction"] in {0, 1}
    assert body["label"] in {"malignant", "benign"}
    assert 0.0 <= body["probability"] <= 1.0
    assert "trace_id" in body


def test_predict_invalid_input_length(monkeypatch):
    monkeypatch.setattr(api_module, "model", _get_loaded_model())
    client = TestClient(api_module.app)
    resp = client.post("/predict", json={"features": [0.1, 0.2, 0.3]})
    assert resp.status_code == 422


def test_predict_invalid_input_type(monkeypatch):
    monkeypatch.setattr(api_module, "model", _get_loaded_model())
    client = TestClient(api_module.app)
    resp = client.post("/predict", json={"features": ["invalid"] * 30})
    assert resp.status_code == 422


def test_metrics_endpoint_exposes_prometheus():
    client = TestClient(api_module.app)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "api_requests_total" in resp.text
    assert "api_request_duration_seconds" in resp.text
