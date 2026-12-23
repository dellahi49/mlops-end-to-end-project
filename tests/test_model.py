"""Tests unitaires du modèle et des prédictions (Cours 6 — TP 3, p. 11 & 21)."""

from __future__ import annotations

import numpy as np

from src.model import build_model, get_data_split, load_data


def test_data_shape():
    """Vérifie la forme exacte du dataset Breast Cancer Wisconsin."""
    X, y = load_data()
    assert X.shape[0] == len(y)
    assert X.shape[1] == 30


def test_training_and_predictions():
    """Vérifie l'entraînement du pipeline et le format des prédictions."""
    X_train, X_test, y_train, y_test = get_data_split()

    model = build_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    assert len(predictions) == len(y_test)
    assert set(predictions).issubset({0, 1})
    assert np.isfinite(predictions).all()
    assert probabilities.shape == (len(y_test), 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


def test_pipeline_handles_missing_values():
    """Vérifie que SimpleImputer dans le pipeline gère des NaN sans fuite ni crash."""
    X_train, X_test, y_train, _ = get_data_split()
    X_test_with_nan = X_test.copy()
    X_test_with_nan[0, 0] = np.nan

    model = build_model()
    model.fit(X_train, y_train)
    pred = model.predict(X_test_with_nan)

    assert len(pred) == len(X_test)
    assert set(pred).issubset({0, 1})
