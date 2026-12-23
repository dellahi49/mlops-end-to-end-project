"""Schémas Pydantic de validation des requêtes et réponses (Cours 8 — TP 5, p. 10)."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    """Entrée attendue par `POST /predict` : exactement 30 variables numériques finies."""

    features: list[float] = Field(
        ...,
        min_length=30,
        max_length=30,
        description="30 numeric input features from Breast Cancer Wisconsin dataset",
        examples=[
            [
                17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001,
                0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4,
                0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
                25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119,
                0.2654, 0.4601, 0.1189,
            ]
        ],
    )

    @field_validator("features")
    @classmethod
    def check_finite_features(cls, values: list[float]) -> list[float]:
        for idx, value in enumerate(values):
            if not math.isfinite(value):
                raise ValueError(f"La feature à l'index {idx} n'est pas finie : {value}")
        return values


class PredictionResponse(BaseModel):
    """Réponse structurée retournée par `POST /predict`."""

    prediction: int = Field(..., description="Classe prédite (0=malignant, 1=benign)")
    label: str = Field(..., description="Libellé lisible de la classe prédite")
    probability: float = Field(..., ge=0.0, le=1.0, description="Probabilité maximale estimée")
    model_name: str
    model_alias: str
    trace_id: str


class HealthResponse(BaseModel):
    """État de disponibilité du service."""

    status: str
    model_loaded: bool
    model_source: str | None
    model_name: str
    model_alias: str
