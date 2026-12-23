"""Tests du pipeline Data Engineering (Cours 2 : idempotence & formats CSV/JSON/Parquet)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_pipeline import (
    deduplicate_idempotent,
    extract_raw_dataset,
    save_multi_format,
)
from src.data_quality import ID_COLUMN


def test_idempotent_ingestion_no_duplicates(tmp_path: Path):
    """Exécuter la fusion deux fois avec les mêmes données ne crée aucun doublon."""
    raw_df, _ = extract_raw_dataset()
    subset = raw_df.head(10).copy()

    # Premier chargement
    first_run = deduplicate_idempotent(subset, existing_path=None, key_columns=[ID_COLUMN])
    parquet_path = tmp_path / "measurements.parquet"
    first_run.to_parquet(parquet_path, index=False)

    # Deuxième chargement identique
    second_run = deduplicate_idempotent(subset, existing_path=parquet_path, key_columns=[ID_COLUMN])

    assert len(first_run) == 10
    assert len(second_run) == 10
    assert second_run[ID_COLUMN].is_unique


def test_multi_format_serialization(tmp_path: Path):
    """Vérifie l'export CSV, JSON et Parquet et la cohérence des données relues."""
    raw_df, _ = extract_raw_dataset()
    sample = raw_df.head(20).copy()

    stats = save_multi_format(sample, tmp_path, "sample")
    assert (tmp_path / "sample.csv").exists()
    assert (tmp_path / "sample.json").exists()
    assert (tmp_path / "sample.parquet").exists()
    assert stats["parquet"]["sha256"]

    reloaded_csv = pd.read_csv(tmp_path / "sample.csv")
    reloaded_json = pd.read_json(tmp_path / "sample.json")
    reloaded_parquet = pd.read_parquet(tmp_path / "sample.parquet")

    assert len(reloaded_csv) == len(reloaded_json) == len(reloaded_parquet) == 20
