"""Entraînement et enregistrement versionné d'un modèle dans MLflow Model Registry.

Référence : Cours 7 (TP 4, p. 20) — `train_register.py`.
Usage :
    python -m src.train_register --c-value 0.1 --max-iter 500 --run-name v1_baseline
    python -m src.train_register --c-value 1.0 --max-iter 1000 --run-name v2_regularized
"""

from __future__ import annotations

import argparse
import logging
import subprocess
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from src.config import load_params, settings
from src.model import build_model
from src.train import evaluate_predictions, load_train_test_arrays

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("train-register")


def get_git_commit() -> str:
    """Retourne le hash court du commit Git courant (traçabilité Cours 7 & 10)."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "uncommitted"


def train_and_register(
    c_value: float = 1.0,
    max_iter: int = 1000,
    imputer_strategy: str = "median",
    run_name: str | None = None,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Entraîne un pipeline Scikit-learn, loggue dans MLflow et crée une version du modèle."""
    params = load_params()
    data_cfg = params["data"]

    uri = tracking_uri or settings.mlflow_tracking_uri
    exp_name = experiment_name or settings.mlflow_experiment_name
    reg_name = model_name or settings.model_name

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(exp_name)

    X_train, X_test, y_train, y_test, data_source = load_train_test_arrays(
        test_size=float(data_cfg["test_size"]),
        random_state=int(data_cfg["random_state"]),
    )

    model = build_model(
        max_iter=max_iter,
        c_value=c_value,
        random_state=int(data_cfg["random_state"]),
        imputer_strategy=imputer_strategy,
    )

    with mlflow.start_run(run_name=run_name or f"logreg_C{c_value}") as run:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, pred, proba)

        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("C", c_value)
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_param("imputer_strategy", imputer_strategy)
        mlflow.log_param("test_size", float(data_cfg["test_size"]))
        mlflow.log_param("data_source", data_source)

        mlflow.log_metrics(metrics)

        mlflow.set_tag("git_commit", get_git_commit())
        mlflow.set_tag("dataset", data_cfg["dataset_name"])
        mlflow.set_tag("course_tp", "TP4_Model_Registry")

        signature = infer_signature(X_train[:5], model.predict(X_train[:5]))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_train[:2],
        )

        run_id = run.info.run_id
        model_uri = f"runs:/{run_id}/model"
        registered = mlflow.register_model(model_uri=model_uri, name=reg_name)

    result = {
        "model_name": reg_name,
        "version": str(registered.version),
        "run_id": run_id,
        "run_name": run_name or f"logreg_C{c_value}",
        "hyperparameters": {
            "C": c_value,
            "max_iter": max_iter,
            "imputer_strategy": imputer_strategy,
        },
        "metrics": metrics,
        "tracking_uri": uri,
    }
    logger.info(
        "Modèle enregistré : %s v%s | Accuracy=%.4f F1=%.4f Precision=%.4f Recall=%.4f",
        reg_name,
        result["version"],
        metrics["accuracy"],
        metrics["f1_score"],
        metrics["precision"],
        metrics["recall"],
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraîne et enregistre un modèle dans MLflow.")
    parser.add_argument("--c-value", type=float, default=1.0, help="Paramètre C de LogisticRegression.")
    parser.add_argument("--max-iter", type=int, default=1000, help="Nombre maximal d'itérations.")
    parser.add_argument(
        "--imputer-strategy",
        type=str,
        default="median",
        choices=["median", "mean", "most_frequent"],
    )
    parser.add_argument("--run-name", type=str, default=None, help="Nom lisible du run MLflow.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_register(
        c_value=args.c_value,
        max_iter=args.max_iter,
        imputer_strategy=args.imputer_strategy,
        run_name=args.run_name,
    )
