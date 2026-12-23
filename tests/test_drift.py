"""Tests unitaires de détection de dérive (Cours 9 — TP 6)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from monitoring.drift_detection import (
    analyze_drift,
    compute_psi,
    run_course_weather_demo,
)


def test_course_weather_drift_detected():
    """L'exemple du Cours 9 (p. 22-23) doit détecter une dérive sur temperature et humidity."""
    report = run_course_weather_demo()
    assert report["global_drift_alert"] is True
    assert report["drifted_features_count"] == 2
    for feat in report["features"]:
        assert feat["ks_p_value"] < 0.05
        assert feat["psi"] > 0.20


def test_no_drift_on_identical_distributions():
    """Deux échantillons issus de la même loi ne doivent pas déclencher d'alerte PSI forte."""
    rng = np.random.default_rng(7)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 1000)})
    prod = pd.DataFrame({"x": rng.normal(0, 1, 1000)})
    psi = compute_psi(ref["x"].to_numpy(), prod["x"].to_numpy())
    assert psi < 0.10

    report = analyze_drift(ref, prod, features=["x"])
    assert report["features"][0]["severity"] in {"NONE", "MEDIUM"}
