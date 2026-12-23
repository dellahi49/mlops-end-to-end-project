"""Pipeline Data Engineering ETL idempotent et multi-formats (CSV, JSON, Parquet).

Référence : Cours 2 — Data Engineering : ingestion, stockage et pipelines
  - ETL (Extract -> Transform -> Load)
  - Formats CSV, JSON et Apache Parquet (stockage colonnaire, p. 13-15)
  - Idempotence via clé unique et déduplication (p. 24-25)
  - Séparation stricte train / val / test avant tout fit (Cours 3, p. 22 & 25)
  - Data Lineage & empreinte SHA-256 (Cours 3, p. 30-31)
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DATA_REFERENCE_DIR,
    REPORTS_DIR,
    load_params,
)
from src.data_quality import (
    ID_COLUMN,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    check_no_entity_leakage,
    compute_file_sha256,
    validate_dataset,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("data-pipeline")


def sanitize_feature_names(names: list[str]) -> list[str]:
    """Normalise les noms de colonnes (snake_case ASCII simple)."""
    return [name.strip().lower().replace(" ", "_") for name in names]


def extract_raw_dataset() -> tuple[pd.DataFrame, list[str]]:
    """Extrait le dataset Breast Cancer Wisconsin avec clé métier et horodatage."""
    dataset = load_breast_cancer(as_frame=True)
    feature_names = sanitize_feature_names(list(dataset.feature_names))
    df = dataset.data.copy()
    df.columns = feature_names
    df[TARGET_COLUMN] = dataset.target.astype(int)
    df.insert(0, ID_COLUMN, [f"BC-{i:04d}" for i in range(len(df))])
    # Date fixe déterministe pour préserver l'idempotence des sorties
    df[TIMESTAMP_COLUMN] = "2026-12-01T00:00:00+00:00"
    return df, feature_names


def deduplicate_idempotent(
    new_df: pd.DataFrame,
    existing_path: Path | None = None,
    key_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Fusionne de manière idempotente en éliminant les doublons sur clé unique.

    Même entrée + même contexte = même état final (Cours 2, p. 24-25).
    """
    keys = key_columns or [ID_COLUMN]
    if existing_path and existing_path.exists():
        if existing_path.suffix == ".parquet":
            existing_df = pd.read_parquet(existing_path)
        else:
            existing_df = pd.read_csv(existing_path)
        merged = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        merged = new_df.copy()

    deduped = merged.drop_duplicates(subset=keys, keep="last").sort_values(by=keys)
    return deduped.reset_index(drop=True)


def save_multi_format(df: pd.DataFrame, base_dir: Path, stem: str) -> dict[str, dict[str, Any]]:
    """Sauvegarde en CSV, JSON et Parquet et compare les tailles (Cours 2, p. 13-15)."""
    base_dir.mkdir(parents=True, exist_ok=True)
    csv_path = base_dir / f"{stem}.csv"
    json_path = base_dir / f"{stem}.json"
    parquet_path = base_dir / f"{stem}.parquet"

    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", lines=False)
    df.to_parquet(parquet_path, index=False, engine="pyarrow")

    return {
        "csv": {"path": csv_path.name, "size_bytes": csv_path.stat().st_size},
        "json": {"path": json_path.name, "size_bytes": json_path.stat().st_size},
        "parquet": {
            "path": parquet_path.name,
            "size_bytes": parquet_path.stat().st_size,
            "sha256": compute_file_sha256(parquet_path),
        },
    }


def split_dataset_stratified(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sépare de manière stratifiée train / val / test avant tout prétraitement.

    Par défaut : 20% test indépendant, puis 20% de (train+val) pour val -> 64% / 16% / 20%.
    """
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COLUMN],
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size,
        random_state=random_state,
        stratify=train_val_df[TARGET_COLUMN],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def run_data_pipeline() -> dict[str, Any]:
    """Exécute le pipeline complet : Extraction -> Idempotence -> Validation -> Split -> Stockage."""
    params = load_params()
    data_cfg = params["data"]

    for directory in (DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_REFERENCE_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    logger.info("1/5 Extraction du dataset brut (%s)", data_cfg["dataset_name"])
    raw_df, feature_columns = extract_raw_dataset()

    logger.info("2/5 Chargement idempotent multi-formats (CSV, JSON, Parquet)")
    raw_parquet = DATA_RAW_DIR / "breast_cancer_raw.parquet"
    curated_raw = deduplicate_idempotent(raw_df, existing_path=raw_parquet, key_columns=[ID_COLUMN])
    format_stats = save_multi_format(curated_raw, DATA_RAW_DIR, "breast_cancer_raw")

    logger.info("3/5 Validation de schéma, complétude, unicité, validité et anomalies IQR")
    quality_report = validate_dataset(curated_raw, feature_columns=feature_columns)

    logger.info("4/5 Séparation stratifiée train / val / test (avant tout fit — anti-leakage)")
    train_df, val_df, test_df = split_dataset_stratified(
        curated_raw,
        test_size=float(data_cfg["test_size"]),
        val_size=float(data_cfg["val_size"]),
        random_state=int(data_cfg["random_state"]),
    )
    leakage_check = check_no_entity_leakage(train_df, val_df, test_df, key_col=ID_COLUMN)

    logger.info("5/5 Sauvegarde des jeux préparés (Parquet + CSV) et de la référence drift")
    for name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        split_df.to_parquet(DATA_PROCESSED_DIR / f"{name}.parquet", index=False)
        split_df.to_csv(DATA_PROCESSED_DIR / f"{name}.csv", index=False)

    # Jeu de référence pour la détection de dérive (Cours 9 — TP 6)
    reference_df = train_df[feature_columns].copy()
    reference_df.to_parquet(DATA_REFERENCE_DIR / "reference.parquet", index=False)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": data_cfg["dataset_name"],
        "idempotency_verified": len(curated_raw) == len(raw_df),
        "raw_formats_comparison": format_stats,
        "quality_validation": quality_report,
        "leakage_checks": leakage_check,
        "splits": {
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
        },
        "feature_columns": feature_columns,
    }

    report_path = REPORTS_DIR / "data_quality_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    logger.info(
        "Pipeline données terminé avec succès : %d lignes (train=%d, val=%d, test=%d)",
        len(curated_raw),
        len(train_df),
        len(val_df),
        len(test_df),
    )
    return report


if __name__ == "__main__":
    run_data_pipeline()
