"""Tests de performance minimale du modèle (Cours 6 — TP 3, p. 12 & Cours 7 — TP 4, p. 9)."""

from __future__ import annotations

import json

from src.config import REPORTS_DIR
from src.train import train_and_save


def test_model_meets_acceptance_thresholds():
    """Vérifie que le modèle satisfait les seuils pédagogiques (>= 0.90)."""
    metrics_path = REPORTS_DIR / "metrics.json"
    if not metrics_path.exists():
        train_and_save()

    with metrics_path.open("r", encoding="utf-8") as fh:
        metrics = json.load(fh)

    assert metrics["accuracy"] >= 0.90
    assert metrics["f1_score"] >= 0.90
    assert metrics["precision"] >= 0.85
    assert metrics["recall"] >= 0.85
