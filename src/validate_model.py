"""Validation d'une version enregistrée dans MLflow et attribution de l'alias `candidate`.

Référence : Cours 7 (TP 4, p. 9, 11, 21) — `validate_model.py`.
Une version plus récente n'est PAS automatiquement meilleure : elle doit satisfaire
tous les critères de validation avant de recevoir l'alias `candidate`.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import mlflow
from mlflow import MlflowClient

from src.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("validate-model")


def validate_model_version(
    version: str | None = None,
    min_accuracy: float | None = None,
    min_f1: float | None = None,
    tracking_uri: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Vérifie les seuils de qualité et attribue l'alias `candidate` uniquement si validé."""
    uri = tracking_uri or settings.mlflow_tracking_uri
    reg_name = model_name or settings.model_name
    acc_threshold = min_accuracy if min_accuracy is not None else settings.min_accuracy
    f1_threshold = min_f1 if min_f1 is not None else settings.min_f1

    mlflow.set_tracking_uri(uri)
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{reg_name}'")
    if not versions:
        raise RuntimeError(f"Aucune version enregistrée trouvée pour '{reg_name}'.")

    if version is None:
        target_version = max(versions, key=lambda v: int(v.version))
    else:
        matches = [v for v in versions if str(v.version) == str(version)]
        if not matches:
            raise ValueError(f"Version {version} introuvable pour '{reg_name}'.")
        target_version = matches[0]

    run = client.get_run(target_version.run_id)
    accuracy = float(run.data.metrics.get("accuracy", 0.0))
    f1 = float(run.data.metrics.get("f1_score", 0.0))
    precision = float(run.data.metrics.get("precision", 0.0))
    recall = float(run.data.metrics.get("recall", 0.0))

    passed = accuracy >= acc_threshold and f1 >= f1_threshold
    if passed:
        client.set_registered_model_alias(reg_name, "candidate", target_version.version)
        client.set_model_version_tag(reg_name, target_version.version, "validation_status", "PASSED")
        logger.info(
            "Validation RÉUSSIE pour %s v%s (Accuracy=%.4f >= %.2f, F1=%.4f >= %.2f) -> alias 'candidate' attribué.",
            reg_name,
            target_version.version,
            accuracy,
            acc_threshold,
            f1,
            f1_threshold,
        )
    else:
        client.set_model_version_tag(reg_name, target_version.version, "validation_status", "FAILED")
        logger.warning(
            "Validation ÉCHOUÉE pour %s v%s (Accuracy=%.4f < %.2f ou F1=%.4f < %.2f) -> promotion rejetée.",
            reg_name,
            target_version.version,
            accuracy,
            acc_threshold,
            f1,
            f1_threshold,
        )

    return {
        "model_name": reg_name,
        "version": str(target_version.version),
        "run_id": target_version.run_id,
        "metrics": {
            "accuracy": accuracy,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
        },
        "thresholds": {
            "min_accuracy": acc_threshold,
            "min_f1": f1_threshold,
        },
        "passed": passed,
        "alias_assigned": "candidate" if passed else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Valide une version de modèle MLflow.")
    parser.add_argument("--version", type=str, default=None, help="Numéro de version (défaut: dernière).")
    parser.add_argument("--min-accuracy", type=float, default=None)
    parser.add_argument("--min-f1", type=float, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = validate_model_version(
        version=args.version,
        min_accuracy=args.min_accuracy,
        min_f1=args.min_f1,
    )
    if not result["passed"]:
        raise SystemExit(1)
