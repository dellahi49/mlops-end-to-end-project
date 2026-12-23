"""Simulation et détection de data drift (test KS, PSI et distance de Jensen-Shannon).

Références : Cours 9 (TP 6, p. 14, 22-24)
  - Test statistique de Kolmogorov-Smirnov (`scipy.stats.ks_2samp`, p-value < 0.05)
  - Population Stability Index (PSI) :
      PSI = sum((P_i - Q_i) * ln(P_i / Q_i))
    Conventions indicatives : < 0.10 stable, 0.10-0.20 modéré, >= 0.20 fort (p. 14)
  - Distance de Jensen-Shannon
  - Inclut à la fois :
      1) L'exemple exact du cours (temperature / humidity)
      2) L'analyse sur le dataset réel Breast Cancer Wisconsin
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from src.config import (
    DATA_PRODUCTION_DIR,
    DATA_REFERENCE_DIR,
    REPORTS_DIR,
    load_params,
)
from src.data_pipeline import extract_raw_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("drift-detection")


def compute_psi(reference: np.ndarray, production: np.ndarray, bins: int = 10) -> float:
    """Calcule le Population Stability Index (PSI) entre deux distributions 1D."""
    ref = np.asarray(reference, dtype=float)
    prod = np.asarray(production, dtype=float)

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0

    # Étendre les bornes externes pour couvrir les valeurs hors plage en production
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    prod_counts, _ = np.histogram(prod, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), eps, None)
    prod_pct = np.clip(prod_counts / max(prod_counts.sum(), 1), eps, None)

    psi = float(np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct)))
    return round(psi, 4)


def compute_js_distance(reference: np.ndarray, production: np.ndarray, bins: int = 10) -> float:
    """Calcule la distance de Jensen-Shannon entre deux distributions numériques."""
    low = float(min(np.min(reference), np.min(production)))
    high = float(max(np.max(reference), np.max(production)))
    if low == high:
        return 0.0
    edges = np.linspace(low, high, bins + 1)
    p, _ = np.histogram(reference, bins=edges, density=False)
    q, _ = np.histogram(production, bins=edges, density=False)
    p = p / max(p.sum(), 1)
    q = q / max(q.sum(), 1)
    return round(float(jensenshannon(p, q)), 4)


def analyze_drift(
    reference_df: pd.DataFrame,
    production_df: pd.DataFrame,
    features: list[str],
    alpha: float = 0.05,
    psi_threshold: float = 0.20,
) -> dict[str, Any]:
    """Compare référence vs production feature par feature (KS + PSI + Jensen-Shannon)."""
    feature_results: list[dict[str, Any]] = []
    drifted_features: list[str] = []

    for feature in features:
        ref_vals = reference_df[feature].dropna().to_numpy(dtype=float)
        prod_vals = production_df[feature].dropna().to_numpy(dtype=float)

        ks_stat, p_value = ks_2samp(ref_vals, prod_vals)
        psi = compute_psi(ref_vals, prod_vals)
        js_dist = compute_js_distance(ref_vals, prod_vals)
        drift_detected = bool(p_value < alpha or psi >= psi_threshold)

        if drift_detected:
            drifted_features.append(feature)

        feature_results.append(
            {
                "feature": feature,
                "ref_mean": round(float(np.mean(ref_vals)), 4),
                "prod_mean": round(float(np.mean(prod_vals)), 4),
                "ks_statistic": round(float(ks_stat), 4),
                "ks_p_value": round(float(p_value), 6),
                "psi": psi,
                "jensen_shannon": js_dist,
                "drift_detected": drift_detected,
                "severity": (
                    "HIGH" if psi >= psi_threshold else ("MEDIUM" if p_value < alpha else "NONE")
                ),
            }
        )

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "alpha": alpha,
        "psi_threshold": psi_threshold,
        "total_features_checked": len(features),
        "drifted_features_count": len(drifted_features),
        "drifted_share": round(len(drifted_features) / max(len(features), 1), 4),
        "global_drift_alert": len(drifted_features) > 0,
        "drifted_features": drifted_features,
        "note": (
            "Une dérive statistique ne prouve pas à elle seule une baisse de performance "
            "du modèle : vérifier la qualité des données, l'impact métier et les labels réels."
        ),
        "features": feature_results,
    }


def run_course_weather_demo(alpha: float = 0.05, psi_threshold: float = 0.20) -> dict[str, Any]:
    """Reproduit l'exemple exact de simulation de dérive du Cours 9 (p. 22-23)."""
    rng = np.random.default_rng(42)
    reference = pd.DataFrame(
        {
            "temperature": rng.normal(28, 3, 1000),
            "humidity": rng.normal(60, 8, 1000),
        }
    )
    production = pd.DataFrame(
        {
            "temperature": rng.normal(35, 4, 1000),
            "humidity": rng.normal(48, 10, 1000),
        }
    )
    report = analyze_drift(
        reference, production, features=["temperature", "humidity"], alpha=alpha, psi_threshold=psi_threshold
    )
    report["scenario"] = "Cours 9 TP 6 — Exemple temperature / humidity"
    return report


def run_breast_cancer_drift_check() -> dict[str, Any]:
    """Simule une dérive réaliste sur les capteurs/features du modèle Breast Cancer."""
    params = load_params()
    drift_cfg = params["drift"]
    alpha = float(drift_cfg["alpha"])
    psi_threshold = float(drift_cfg["psi_threshold"])
    shift_std = float(drift_cfg["shift_std"])
    rng = np.random.default_rng(int(drift_cfg["random_state"]))

    DATA_REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    ref_path = DATA_REFERENCE_DIR / "reference.parquet"
    if ref_path.exists():
        reference_df = pd.read_parquet(ref_path)
    else:
        raw_df, feature_cols = extract_raw_dataset()
        reference_df = raw_df[feature_cols].copy()
        reference_df.to_parquet(ref_path, index=False)

    features = list(reference_df.columns)
    production_df = reference_df.copy()

    # Injection d'une dérive simulée sur les 5 premières variables uniquement
    shifted_cols = features[:5]
    for col in shifted_cols:
        std = float(reference_df[col].std())
        production_df[col] = reference_df[col] + shift_std * std + rng.normal(0, 0.1 * std, len(reference_df))

    prod_path = DATA_PRODUCTION_DIR / "production_drifted.parquet"
    production_df.to_parquet(prod_path, index=False)

    report = analyze_drift(
        reference_df, production_df, features=features, alpha=alpha, psi_threshold=psi_threshold
    )
    report["scenario"] = "Breast Cancer Wisconsin — dérive simulée sur 5 features"
    report["injected_drift_features"] = shifted_cols

    # Sauvegarder les rapports
    bc_report_path = REPORTS_DIR / "drift_report.json"
    with bc_report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    weather_report = run_course_weather_demo(alpha=alpha, psi_threshold=psi_threshold)
    weather_report_path = REPORTS_DIR / "drift_report_weather.json"
    with weather_report_path.open("w", encoding="utf-8") as fh:
        json.dump(weather_report, fh, indent=2)

    logger.info(
        "Analyse drift Breast Cancer : %d/%d features en dérive (alerte=%s)",
        report["drifted_features_count"],
        report["total_features_checked"],
        report["global_drift_alert"],
    )
    logger.info(
        "Analyse drift météo (Cours 9 p.22-23) : %d/%d features en dérive",
        weather_report["drifted_features_count"],
        weather_report["total_features_checked"],
    )
    return report


if __name__ == "__main__":
    run_breast_cancer_drift_check()
