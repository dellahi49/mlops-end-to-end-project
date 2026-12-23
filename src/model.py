"""Définition du modèle ML et du chargement des données.

Référence : Cours 6 (TP 3, p. 20) et Cours 3 (p. 28 — Pipeline Scikit-learn anti-leakage).
Fonctions exposées conformément au TP 3 :
  - load_data()
  - build_model()
  - get_data_split()
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COUNT = 30
TARGET_LABELS = {0: "malignant", 1: "benign"}


def load_data() -> tuple[np.ndarray, np.ndarray]:
    """Charge le dataset Breast Cancer Wisconsin (X, y)."""
    dataset = load_breast_cancer()
    return dataset.data, dataset.target


def build_model(
    max_iter: int = 1000,
    c_value: float = 1.0,
    random_state: int = 42,
    imputer_strategy: str = "median",
) -> Pipeline:
    """Construit le pipeline Scikit-learn reproductible sans fuite de données.

    L'imputation et la standardisation sont ajustées uniquement sur X_train
    lors de l'appel à `model.fit(X_train, y_train)` (Cours 3, p. 28).
    """
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy=imputer_strategy)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(C=c_value, max_iter=max_iter, random_state=random_state),
            ),
        ]
    )


def get_data_split(
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sépare de façon stratifiée le dataset en train / test."""
    X, y = load_data()
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
