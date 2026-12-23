"""Pipeline MLOps automatisé de bout en bout (orchestrateur de synthèse).

Référence : Cours 10 (TP 7, p. 18-20) — relie les étapes de tous les cours :
  1. Ingestion ETL idempotente & multi-formats (Cours 2)
  2. Contrôles qualité, validation de schéma & anti-leakage (Cours 3)
  3. Entraînement reproductible & évaluation (Cours 6 — TP 3)
  4. Enregistrement multi-versions, validation par seuils & promotion MLflow (Cours 7 — TP 4)
  5. Simulation & détection de dérive statistique (Cours 9 — TP 6)
  6. Tests de fumée sur l'API FastAPI & manifeste de traçabilité (Cours 8 & 10)
"""

from __future__ import annotations

import json
import logging
import platform
import sys
from datetime import UTC, datetime
from typing import Any

from fastapi.testclient import TestClient

from monitoring.drift_detection import run_breast_cancer_drift_check
from src.config import DATA_RAW_DIR, REPORTS_DIR, load_params, settings
from src.data_pipeline import extract_raw_dataset, run_data_pipeline
from src.data_quality import compute_file_sha256
from src.promote_model import promote_candidate_to_champion
from src.train import train_and_save
from src.train_register import get_git_commit, train_and_register
from src.validate_model import validate_model_version

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("mlops-pipeline")


def run_smoke_tests() -> dict[str, Any]:
    """Vérifie l'API FastAPI via TestClient (/health, /predict valide/invalide, /metrics)."""
    import app.main as api_module

    # S'assurer que l'API charge le modèle `champion` depuis le registre local
    with TestClient(api_module.app) as client:
        health_resp = client.get("/health")
        if health_resp.status_code != 200:
            raise RuntimeError(f"Smoke test /health échoué : {health_resp.status_code} {health_resp.text}")

        raw_df, feature_cols = extract_raw_dataset()
        sample_features = [float(v) for v in raw_df.iloc[0][feature_cols].tolist()]

        pred_resp = client.post("/predict", json={"features": sample_features})
        if pred_resp.status_code != 200:
            raise RuntimeError(f"Smoke test /predict échoué : {pred_resp.status_code} {pred_resp.text}")
        pred_body = pred_resp.json()

        bad_resp = client.post("/predict", json={"features": [1.0, 2.0]})
        if bad_resp.status_code != 422:
            raise RuntimeError(f"Smoke test validation 422 échoué : reçu {bad_resp.status_code}")

        metrics_resp = client.get("/metrics")
        if metrics_resp.status_code != 200 or "api_requests_total" not in metrics_resp.text:
            raise RuntimeError("Smoke test /metrics Prometheus échoué")

    report = {
        "status": "PASSED",
        "health_status": health_resp.status_code,
        "valid_predict_status": pred_resp.status_code,
        "valid_predict_response": pred_body,
        "invalid_predict_status": bad_resp.status_code,
        "metrics_endpoint_ok": True,
    }
    with (REPORTS_DIR / "smoke_test_report.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Smoke tests API réussis : %s", pred_body)
    return report


def run_pipeline() -> dict[str, Any]:
    """Orchestre la chaîne MLOps complète avec garde-fous qualité et traçabilité."""
    params = load_params()
    min_f1 = float(params["validation"]["min_f1"])
    min_acc = float(params["validation"]["min_accuracy"])
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=== ÉTAPE 1/6 : Pipeline de données & qualité (Cours 2 & 3) ===")
    data_report = run_data_pipeline()

    logger.info("=== ÉTAPE 2/6 : Entraînement local & métriques (Cours 6 — TP 3) ===")
    train_report = train_and_save()
    if train_report["f1_score"] < min_f1 or train_report["accuracy"] < min_acc:
        raise ValueError(
            f"Validation du modèle échouée : Accuracy={train_report['accuracy']}, "
            f"F1={train_report['f1_score']} (seuils: {min_acc}/{min_f1})"
        )

    logger.info("=== ÉTAPE 3/6 : Enregistrement MLflow & cycle de versions (Cours 7 — TP 4) ===")
    v1 = train_and_register(c_value=0.1, max_iter=500, run_name="v1_baseline_C0.1")
    v2 = train_and_register(c_value=1.0, max_iter=1000, run_name="v2_regularized_C1.0")
    v3 = train_and_register(c_value=5.0, max_iter=1000, run_name="v3_candidate_C5.0")

    val_v1 = validate_model_version(version=v1["version"], min_accuracy=min_acc, min_f1=min_f1)
    promo_v1 = promote_candidate_to_champion() if val_v1["passed"] else {"promoted": False}

    val_v2 = validate_model_version(version=v2["version"], min_accuracy=min_acc, min_f1=min_f1)
    promo_v2 = (
        promote_candidate_to_champion(require_improvement=True)
        if val_v2["passed"]
        else {"promoted": False}
    )

    val_v3 = validate_model_version(version=v3["version"], min_accuracy=min_acc, min_f1=min_f1)

    comparison = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model_name": settings.model_name,
        "thresholds": {"min_accuracy": min_acc, "min_f1": min_f1},
        "versions": [
            {"label": "v1", **v1, "validation": val_v1, "promotion": promo_v1},
            {"label": "v2", **v2, "validation": val_v2, "promotion": promo_v2},
            {"label": "v3", **v3, "validation": val_v3},
        ],
        "final_champion_version": (
            promo_v2.get("champion_version")
            if promo_v2.get("promoted")
            else promo_v1.get("champion_version")
        ),
    }
    with (REPORTS_DIR / "model_comparison.json").open("w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2)

    logger.info("=== ÉTAPE 4/6 : Détection de dérive (Cours 9 — TP 6) ===")
    drift_report = run_breast_cancer_drift_check()

    logger.info("=== ÉTAPE 5/6 : Tests de fumée sur l'API FastAPI (Cours 8 & 10) ===")
    smoke_report = run_smoke_tests()

    logger.info("=== ÉTAPE 6/6 : Génération du manifeste de traçabilité (Cours 10) ===")
    raw_parquet = DATA_RAW_DIR / "breast_cancer_raw.parquet"
    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "pipeline_status": "SUCCESS",
        "git_commit": get_git_commit(),
        "python_version": platform.python_version(),
        "dataset": {
            "name": params["data"]["dataset_name"],
            "raw_parquet_sha256": compute_file_sha256(raw_parquet),
            "row_count": data_report["quality_validation"]["row_count"],
        },
        "local_metrics": {
            "accuracy": train_report["accuracy"],
            "f1_score": train_report["f1_score"],
            "precision": train_report["precision"],
            "recall": train_report["recall"],
            "roc_auc": train_report["roc_auc"],
        },
        "mlflow_registry": {
            "model_name": settings.model_name,
            "registered_versions": [v1["version"], v2["version"], v3["version"]],
            "champion_version": comparison["final_champion_version"],
            "candidate_version": v3["version"] if val_v3["passed"] else None,
        },
        "drift_monitoring": {
            "drifted_features_count": drift_report["drifted_features_count"],
            "total_features_checked": drift_report["total_features_checked"],
            "global_drift_alert": drift_report["global_drift_alert"],
        },
        "smoke_tests": smoke_report["status"],
    }
    manifest_path = REPORTS_DIR / "pipeline_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    logger.info("Pipeline MLOps complet terminé avec succès ! Manifeste : %s", manifest_path)
    return manifest


if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as exc:  # noqa: BLE001
        logger.error("Échec du pipeline : %s", exc)
        sys.exit(1)
