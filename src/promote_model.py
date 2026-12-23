"""Promotion contrôlée (`candidate` -> `champion`) et rollback dans MLflow Model Registry.

Référence : Cours 7 (TP 4, p. 10-12, 16, 22) — `promote_model.py`.
Dans un environnement réel, la promotion est protégée par une revue et des contrôles
avant de réaffecter l'alias `champion`.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("promote-model")


def promote_candidate_to_champion(
    require_improvement: bool = False,
    tracking_uri: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Promeut la version marquée `candidate` vers l'alias `champion` (avec archive de l'ancienne)."""
    uri = tracking_uri or settings.mlflow_tracking_uri
    reg_name = model_name or settings.model_name

    mlflow.set_tracking_uri(uri)
    client = MlflowClient()

    candidate = client.get_model_version_by_alias(reg_name, "candidate")
    cand_run = client.get_run(candidate.run_id)
    cand_f1 = float(cand_run.data.metrics.get("f1_score", 0.0))

    previous_champion_version: str | None = None
    previous_champion_f1: float | None = None
    try:
        current_champ = client.get_model_version_by_alias(reg_name, "champion")
        previous_champion_version = str(current_champ.version)
        champ_run = client.get_run(current_champ.run_id)
        previous_champion_f1 = float(champ_run.data.metrics.get("f1_score", 0.0))
    except MlflowException:
        pass

    if (
        require_improvement
        and previous_champion_f1 is not None
        and cand_f1 < previous_champion_f1
    ):
        logger.warning(
            "Promotion refusée : candidate v%s (F1=%.4f) < champion v%s (F1=%.4f).",
            candidate.version,
            cand_f1,
            previous_champion_version,
            previous_champion_f1,
        )
        return {
            "promoted": False,
            "reason": "candidate_f1_lower_than_champion",
            "candidate_version": str(candidate.version),
            "candidate_f1": cand_f1,
            "champion_version": previous_champion_version,
            "champion_f1": previous_champion_f1,
        }

    # Conserver la version précédente sous l'alias `previous_champion` pour rollback rapide
    if previous_champion_version and previous_champion_version != str(candidate.version):
        client.set_registered_model_alias(
            reg_name, "previous_champion", previous_champion_version
        )

    client.set_registered_model_alias(reg_name, "champion", candidate.version)
    client.set_model_version_tag(reg_name, candidate.version, "promotion_status", "CHAMPION")

    # Vérification immédiate du chargement par alias (`models:/Name@champion`)
    model_uri = f"models:/{reg_name}@champion"
    loaded = mlflow.pyfunc.load_model(model_uri)
    assert loaded is not None

    logger.info(
        "Promotion réussie : %s v%s -> alias 'champion' (ancienne champion: v%s). Chargement vérifié via %s",
        reg_name,
        candidate.version,
        previous_champion_version or "aucune",
        model_uri,
    )
    return {
        "promoted": True,
        "model_name": reg_name,
        "champion_version": str(candidate.version),
        "champion_f1": cand_f1,
        "previous_champion_version": previous_champion_version,
        "model_uri": model_uri,
    }


def rollback_champion(
    target_version: str | None = None,
    tracking_uri: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Restaure une version stable antérieure comme `champion` (Cours 7 p. 16 & Cours 10 p. 14)."""
    uri = tracking_uri or settings.mlflow_tracking_uri
    reg_name = model_name or settings.model_name

    mlflow.set_tracking_uri(uri)
    client = MlflowClient()

    current = client.get_model_version_by_alias(reg_name, "champion")
    if target_version is None:
        previous = client.get_model_version_by_alias(reg_name, "previous_champion")
        restore_ver = str(previous.version)
    else:
        restore_ver = str(target_version)

    client.set_registered_model_alias(reg_name, "champion", restore_ver)
    logger.warning(
        "ROLLBACK effectué : %s@champion restauré de v%s vers v%s.",
        reg_name,
        current.version,
        restore_ver,
    )
    return {
        "rolled_back": True,
        "from_version": str(current.version),
        "to_version": restore_ver,
        "model_uri": f"models:/{reg_name}@champion",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Promeut ou restaure un modèle champion MLflow.")
    parser.add_argument(
        "--require-improvement",
        action="store_true",
        help="Refuse la promotion si F1(candidate) < F1(champion).",
    )
    parser.add_argument(
        "--rollback",
        action="store_true",
        help="Restaure l'alias champion vers `previous_champion`.",
    )
    parser.add_argument("--to-version", type=str, default=None, help="Version cible pour rollback.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.rollback:
        rollback_champion(target_version=args.to_version)
    else:
        promote_candidate_to_champion(require_improvement=args.require_improvement)
