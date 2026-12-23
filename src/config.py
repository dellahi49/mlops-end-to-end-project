"""Configuration centralisée et externalisée via variables d'environnement.

Référence : Cours 8 (TP 5, p. 18 & 27) et Cours 10 (TP 7, p. 5-6).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Charge `.env` local s'il existe (jamais versionné dans Git)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def load_params(params_path: Path | None = None) -> dict[str, Any]:
    """Charge les hyperparamètres et chemins depuis `params.yaml`."""
    path = params_path or (PROJECT_ROOT / "params.yaml")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass(frozen=True)
class Settings:
    """Paramètres d'exécution externalisés."""

    mlflow_tracking_uri: str = os.getenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    )
    mlflow_experiment_name: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "Model_Registry_Lab")
    model_name: str = os.getenv("MODEL_NAME", "BreastCancerClassifier")
    model_alias: str = os.getenv("MODEL_ALIAS", "champion")

    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    enable_local_model_fallback: bool = (
        os.getenv("ENABLE_LOCAL_MODEL_FALLBACK", "false").lower() == "true"
    )
    api_key: str = os.getenv("API_KEY", "")

    min_accuracy: float = float(os.getenv("MIN_ACCURACY", "0.90"))
    min_f1: float = float(os.getenv("MIN_F1", "0.90"))

    drift_alpha: float = float(os.getenv("DRIFT_ALPHA", "0.05"))
    drift_psi_threshold: float = float(os.getenv("DRIFT_PSI_THRESHOLD", "0.20"))


settings = Settings()

# Chemins standards du projet
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"
DATA_PRODUCTION_DIR = PROJECT_ROOT / "data" / "production"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
