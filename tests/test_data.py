"""Tests de qualité et de validation des données (Cours 3 & Cours 6 — TP 3, p. 10)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_pipeline import extract_raw_dataset, split_dataset_stratified
from src.data_quality import (
    ID_COLUMN,
    TARGET_COLUMN,
    check_no_entity_leakage,
    detect_outliers_iqr,
    validate_agricultural_sample,
    validate_dataset,
)


def test_training_data_quality():
    """Vérifie que le dataset Breast Cancer passe les contrôles qualité du Cours 3."""
    raw_df, feature_cols = extract_raw_dataset()
    report = validate_dataset(raw_df, feature_columns=feature_cols)

    assert report["status"] == "PASSED"
    assert report["row_count"] == 569
    assert report["feature_count"] == 30
    assert report["duplicate_key_count"] == 0
    assert report["total_missing_values"] == 0
    assert report["non_finite_count"] == 0
    assert set(report["target_distribution"].keys()) == {"0", "1"}


def test_validate_rejects_duplicate_keys():
    """Vérifie que la détection d'unicité bloque le pipeline en cas de doublon."""
    raw_df, feature_cols = extract_raw_dataset()
    duplicated = pd.concat([raw_df.head(5), raw_df.head(1)], ignore_index=True)

    with pytest.raises(ValueError, match="doublons"):
        validate_dataset(duplicated, feature_columns=feature_cols)


def test_validate_rejects_negative_measurements():
    """Vérifie qu'une règle métier violée (valeur négative) lève une erreur."""
    raw_df, feature_cols = extract_raw_dataset()
    corrupted = raw_df.copy()
    corrupted.loc[0, feature_cols[0]] = -5.0

    with pytest.raises(ValueError, match="valeurs négatives"):
        validate_dataset(corrupted, feature_columns=feature_cols)


def test_no_entity_leakage_between_splits():
    """Aucun sample_id ne doit apparaître dans deux splits différents."""
    raw_df, _ = extract_raw_dataset()
    train_df, val_df, test_df = split_dataset_stratified(raw_df)
    overlaps = check_no_entity_leakage(train_df, val_df, test_df, key_col=ID_COLUMN)

    assert overlaps == {
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
    }
    assert set(train_df[TARGET_COLUMN].unique()) == {0, 1}


def test_iqr_outlier_detection():
    """Vérifie que la méthode IQR détecte une valeur extrême injectée."""
    series = pd.Series([10, 11, 12, 11, 10, 12, 11, 10, 100])
    result = detect_outliers_iqr(series)
    assert result["outlier_count"] == 1


def test_agricultural_validation_rule():
    """Teste la fonction métier inspirée de l'exemple agricole du Cours 3 (p. 39)."""
    df = pd.DataFrame(
        {
            "parcel_id": ["P01", "P02", "P03"],
            "season": ["2025", "2025", "2025"],
            "temperature": [28.5, 30.1, 29.0],
            "humidity": [45.0, 52.0, 60.0],
            "yield": [4.2, 3.8, 4.5],
        }
    )
    assert validate_agricultural_sample(df) is True
