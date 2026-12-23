"""Contrôles de qualité, validation de schéma, détection d'anomalies et anti-leakage.

Référence : Cours 3 — Qualité, préparation et gouvernance des données
  - Dimensions de qualité : complétude, exactitude, cohérence, validité, unicité, actualité
  - Validation du schéma et règles métier (p. 8-10, 39)
  - Détection des doublons par clé métier (p. 15-16)
  - Méthode IQR pour les valeurs atypiques (p. 18)
  - Contrôles anti-data leakage (p. 20-22)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TARGET_COLUMN = "target"
ID_COLUMN = "sample_id"
TIMESTAMP_COLUMN = "ingested_at"
ALLOWED_TARGET_VALUES = {0, 1}


def compute_file_sha256(file_path: Path) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier pour la traçabilité (Data Lineage)."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> dict[str, Any]:
    """Détecte les valeurs atypiques selon la méthode IQR (Cours 3, p. 18).

    L_min = Q1 - 1.5 * IQR, L_max = Q3 + 1.5 * IQR.
    Note : une valeur atypique est signalée, pas supprimée aveuglément.
    """
    clean = series.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    outlier_mask = (clean < lower) | (clean > upper)
    count = int(outlier_mask.sum())
    return {
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "outlier_count": count,
        "outlier_pct": round(100.0 * count / max(len(clean), 1), 2),
    }


def validate_dataset(
    df: pd.DataFrame,
    feature_columns: list[str],
    max_missing_rate: float = 0.05,
    require_target: bool = True,
) -> dict[str, Any]:
    """Valide un DataFrame selon les 9 catégories de contrôle qualité du Cours 3.

    Lève une AssertionError / ValueError si une règle bloquante échoue.
    Retourne un rapport détaillé sérialisable en JSON.
    """
    if df.empty:
        raise ValueError("Le dataset est vide.")

    # 1. Schéma : colonnes obligatoires
    required = [ID_COLUMN] + list(feature_columns)
    if require_target:
        required.append(TARGET_COLUMN)
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Colonnes obligatoires manquantes : {missing_cols}")

    # 2. Types numériques des features
    non_numeric = [
        col for col in feature_columns if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric:
        raise ValueError(f"Variables explicatives non numériques : {non_numeric}")

    # 3. Complétude : taux de valeurs manquantes par colonne
    missing_rates = {col: round(float(df[col].isna().mean()), 4) for col in required}
    total_missing = int(df[required].isna().sum().sum())
    if df[ID_COLUMN].isna().any():
        raise ValueError(f"Des identifiants '{ID_COLUMN}' sont manquants.")
    if require_target and df[TARGET_COLUMN].isna().any():
        raise ValueError(f"Des labels '{TARGET_COLUMN}' sont manquants.")
    excessive_missing = {
        col: rate for col, rate in missing_rates.items() if rate > max_missing_rate
    }
    if excessive_missing:
        raise ValueError(
            f"Taux de valeurs manquantes > {max_missing_rate:.0%} : {excessive_missing}"
        )

    # 4. Unicité : clé métier `sample_id`
    duplicate_ids = int(df.duplicated(subset=[ID_COLUMN]).sum())
    if duplicate_ids > 0:
        raise ValueError(f"{duplicate_ids} doublons détectés sur la clé '{ID_COLUMN}'.")

    # 5. Validité : valeurs finies & target autorisée & mesures physiques positives
    feature_values = df[feature_columns].to_numpy(dtype=float)
    non_finite_count = int((~np.isfinite(feature_values[~np.isnan(feature_values)])).sum())
    if non_finite_count > 0:
        raise ValueError(f"{non_finite_count} valeurs non finies (inf/-inf) détectées.")

    negative_features = [
        col for col in feature_columns if (df[col].dropna() < 0).any()
    ]
    if negative_features:
        raise ValueError(
            f"Règle métier violée (valeurs négatives impossibles) : {negative_features}"
        )

    target_distribution: dict[str, int] = {}
    if require_target:
        unique_targets = set(df[TARGET_COLUMN].dropna().unique().tolist())
        if not unique_targets.issubset(ALLOWED_TARGET_VALUES):
            raise ValueError(
                f"Classes invalides dans '{TARGET_COLUMN}': {unique_targets} "
                f"(attendues : {ALLOWED_TARGET_VALUES})"
            )
        target_distribution = {
            str(int(k)): int(v) for k, v in df[TARGET_COLUMN].value_counts().sort_index().items()
        }

    # 6. Anomalies (IQR) — signalement informatif, sans suppression aveugle
    iqr_summary = {col: detect_outliers_iqr(df[col]) for col in feature_columns[:5]}
    total_flagged_outliers = sum(
        detect_outliers_iqr(df[col])["outlier_count"] for col in feature_columns
    )

    return {
        "status": "PASSED",
        "row_count": len(df),
        "feature_count": len(feature_columns),
        "total_missing_values": total_missing,
        "max_missing_rate_observed": max(missing_rates.values()),
        "duplicate_key_count": duplicate_ids,
        "non_finite_count": non_finite_count,
        "negative_feature_violations": negative_features,
        "target_distribution": target_distribution,
        "total_iqr_outlier_flags": int(total_flagged_outliers),
        "iqr_sample_summary": iqr_summary,
    }


def check_no_entity_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    key_col: str = ID_COLUMN,
) -> dict[str, int]:
    """Vérifie l'absence d'Entity Leakage entre train, validation et test (Cours 3, p. 21)."""
    train_ids = set(train_df[key_col].tolist())
    val_ids = set(val_df[key_col].tolist())
    test_ids = set(test_df[key_col].tolist())

    overlaps = {
        "train_val_overlap": len(train_ids & val_ids),
        "train_test_overlap": len(train_ids & test_ids),
        "val_test_overlap": len(val_ids & test_ids),
    }
    if any(v > 0 for v in overlaps.values()):
        raise ValueError(f"Entity leakage détecté entre splits : {overlaps}")
    return overlaps


def validate_agricultural_sample(df: pd.DataFrame) -> bool:
    """Validation métier de l'exemple agricole du Cours 3 (p. 39)."""
    required = ["parcel_id", "season", "temperature", "humidity", "yield"]
    assert set(required).issubset(df.columns), "Colonnes obligatoires manquantes"
    assert df["parcel_id"].notna().all(), "parcel_id ne doit pas contenir de nulls"
    assert not df.duplicated(subset=["parcel_id", "season"]).any(), "Doublons (parcel_id, season)"
    assert df["humidity"].dropna().between(0, 100).all(), "Humidité hors de [0, 100]"
    assert df["temperature"].isna().mean() < 0.10, "Trop de valeurs manquantes de température"
    return True
