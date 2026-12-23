"""API REST d'inférence FastAPI instrumentée avec logs structurés et Prometheus.

Références :
  - Cours 8 (TP 5, p. 26-29) : chargement depuis MLflow (`models:/Name@alias`),
    validation Pydantic, endpoints `/`, `/health`, `/predict`, gestion HTTP 422/503/500.
  - Cours 9 (TP 6, p. 7, 9, 20) : logs structurés sans données sensibles,
    métriques Prometheus (`Counter`, `Histogram`, `/metrics`), trace_id par requête.
  - Cours 10 (TP 7, p. 6-7) : configuration externalisée, authentification API optionnelle.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.responses import Response

from app.schemas import HealthResponse, PredictionRequest, PredictionResponse
from src.config import MODELS_DIR, settings
from src.model import TARGET_LABELS

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("ml-api")

# Métriques Prometheus (Cours 9 — TP 6, p. 20)
REQUESTS = Counter(
    "api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status"],
)
LATENCY = Histogram(
    "api_request_duration_seconds",
    "Request processing duration in seconds",
    ["endpoint"],
)
PREDICTIONS = Counter(
    "model_predictions_total",
    "Total model predictions by predicted class",
    ["predicted_class"],
)
ERRORS = Counter(
    "api_errors_total",
    "Total API errors by endpoint",
    ["endpoint", "status"],
)

# État global du modèle chargé une seule fois au démarrage (Cours 8, p. 11)
model: Any = None
model_source: str | None = None


def _load_model_artifact() -> tuple[Any, str]:
    """Charge le modèle depuis MLflow Model Registry par alias (avec fallback local optionnel).

    Note technique importante : `mlflow.pyfunc.load_model` retourne un `PyFuncModel`
    qui n'expose pas `.predict_proba()`. On utilise donc `mlflow.sklearn.load_model`
    pour récupérer directement le Pipeline Scikit-learn et calculer les probabilités.
    """
    model_uri = f"models:/{settings.model_name}@{settings.model_alias}"
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    try:
        loaded = mlflow.sklearn.load_model(model_uri)
        logger.info("Modèle chargé depuis MLflow : %s", model_uri)
        return loaded, model_uri
    except Exception as exc:
        logger.warning("Échec chargement MLflow (%s) : %s", model_uri, exc)
        if settings.enable_local_model_fallback:
            local_path = MODELS_DIR / "model.joblib"
            if local_path.exists():
                loaded = joblib.load(local_path)
                logger.warning("Fallback local activé : %s", local_path)
                return loaded, f"local:{local_path.name}"
        raise RuntimeError(f"Model loading failed from {model_uri}: {exc}") from exc


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Contrôle d'accès API optionnel (actif seulement si API_KEY est défini)."""
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Clé API invalide ou absente.")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Cycle de vie FastAPI : charge le modèle une seule fois au démarrage."""
    global model, model_source
    try:
        model, model_source = _load_model_artifact()
    except (RuntimeError, OSError, ValueError) as exc:
        model = None
        model_source = None
        logger.error("API démarrée en mode dégradé (modèle indisponible) : %s", exc)
    yield
    model = None
    model_source = None


app = FastAPI(
    title="Breast Cancer Inference API",
    description=(
        "Service REST d'inférence MLOps (Master MLDS) — démonstration pédagogique "
        "non destinée à un diagnostic médical réel."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    """Middleware d'observabilité : trace_id, latence, compteur et logs sans PII."""
    trace_id = request.headers.get("X-Trace-Id", uuid.uuid4().hex[:12])
    request.state.trace_id = trace_id
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start

    endpoint = request.url.path
    status_str = str(response.status_code)
    REQUESTS.labels(request.method, endpoint, status_str).inc()
    LATENCY.labels(endpoint).observe(duration)
    if response.status_code >= 400:
        ERRORS.labels(endpoint, status_str).inc()

    response.headers["X-Trace-Id"] = trace_id
    logger.info(
        "trace_id=%s method=%s path=%s status=%s latency=%.4f",
        trace_id,
        request.method,
        endpoint,
        status_str,
        duration,
    )
    return response


@app.get("/")
def home() -> dict[str, str]:
    """Présente le service d'inférence."""
    return {
        "message": "ML Inference API is running",
        "model_name": settings.model_name,
        "model_alias": settings.model_alias,
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
        "disclaimer": "Modèle pédagogique — ne pas utiliser pour un diagnostic médical.",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Vérifie la disponibilité du service et la présence du modèle en mémoire."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_source=model_source,
        model_name=settings.model_name,
        model_alias=settings.model_alias,
    )


@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(verify_api_key)])
def predict(request_body: PredictionRequest, request: Request) -> PredictionResponse:
    """Exécute une prédiction à partir de 30 variables numériques validées."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model unavailable")

    try:
        features = np.array([request_body.features], dtype=float)
        prediction = int(model.predict(features)[0])
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            probability = float(np.max(probabilities))
        else:
            probability = 1.0

        label = TARGET_LABELS.get(prediction, str(prediction))
        PREDICTIONS.labels(label).inc()

        return PredictionResponse(
            prediction=prediction,
            label=label,
            probability=round(probability, 6),
            model_name=settings.model_name,
            model_alias=settings.model_alias,
            trace_id=getattr(request.state, "trace_id", uuid.uuid4().hex[:12]),
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Erreur d'inférence : %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/metrics")
def metrics() -> Response:
    """Expose les métriques au format Prometheus (Cours 9 — TP 6, p. 20)."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
