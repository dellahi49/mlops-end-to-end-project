"""Entraînement local reproductible et génération de `reports/metrics.json`.

Référence : Cours 6 (TP 3, p. 11-12 & 19).
Si les splits préparés par `src.data_pipeline` existent (`data/processed/train.parquet`),
ils sont utilisés pour garantir la cohérence bout-en-bout avec le Cours 2 et le Cours 3.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, load_params
from src.data_quality import ID_COLUMN, TARGET_COLUMN, TIMESTAMP_COLUMN
from src.model import build_model, get_data_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("train")


def load_train_test_arrays(
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Any, Any, Any, Any, str]:
    """Charge train/test depuis les artefacts Parquet (ou fallback sklearn direct)."""
    train_path = DATA_PROCESSED_DIR / "train.parquet"
    val_path = DATA_PROCESSED_DIR / "val.parquet"
    test_path = DATA_PROCESSED_DIR / "test.parquet"

    if train_path.exists() and test_path.exists():
        drop_cols = [ID_COLUMN, TARGET_COLUMN, TIMESTAMP_COLUMN]
        train_df = pd.read_parquet(train_path)
        if val_path.exists():
            val_df = pd.read_parquet(val_path)
            train_df = pd.concat([train_df, val_df], ignore_index=True)
        test_df = pd.read_parquet(test_path)

        feature_cols = [c for c in train_df.columns if c not in drop_cols]
        X_train = train_df[feature_cols].to_numpy(dtype=float)
        y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
        X_test = test_df[feature_cols].to_numpy(dtype=float)
        y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)
        return X_train, X_test, y_train, y_test, "data/processed/*.parquet"

    X_train, X_test, y_train, y_test = get_data_split(
        test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, "sklearn.datasets.load_breast_cancer"


def evaluate_predictions(y_true: Any, y_pred: Any, y_proba: Any) -> dict[str, float]:
    """Calcule l'ensemble des métriques de classification supervisée."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
    }


def train_and_save() -> dict[str, Any]:
    """Entraîne le modèle, sauvegarde `models/model.joblib` et `reports/metrics.json`."""
    params = load_params()
    data_cfg = params["data"]
    model_cfg = params["model"]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, data_source = load_train_test_arrays(
        test_size=float(data_cfg["test_size"]),
        random_state=int(data_cfg["random_state"]),
    )

    model = build_model(
        max_iter=int(model_cfg["max_iter"]),
        c_value=float(model_cfg["c_value"]),
        random_state=int(model_cfg["random_state"]),
        imputer_strategy=str(model_cfg["imputer_strategy"]),
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_predictions(y_test, y_pred, y_proba)

    model_path = MODELS_DIR / "model.joblib"
    joblib.dump(model, model_path)

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "data_source": data_source,
        "model_type": model_cfg["model_type"],
        "hyperparameters": {
            "C": float(model_cfg["c_value"]),
            "max_iter": int(model_cfg["max_iter"]),
            "imputer_strategy": str(model_cfg["imputer_strategy"]),
            "random_state": int(model_cfg["random_state"]),
        },
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        **metrics,
    }

    metrics_path = REPORTS_DIR / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    logger.info("Modèle sauvegardé dans %s", model_path)
    logger.info("Métriques test : %s", metrics)
    return payload


if __name__ == "__main__":
    train_and_save()
