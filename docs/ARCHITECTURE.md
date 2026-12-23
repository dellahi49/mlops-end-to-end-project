# Architecture Data Engineering & MLOps (Cours 2 & Cours 10)

## 1. Vue d'ensemble du système bout-en-bout

Ce projet unifie les **7 cours fournis** (Cours 2, Cours 3, Cours 6/TP 3, Cours 7/TP 4, Cours 8/TP 5, Cours 9/TP 6 et Cours 10/TP 7) en une seule chaîne MLOps reproductible, testée, conteneurisée, instrumentée et sécurisée.

> **Remarque importante** : les Cours 4 et 5 (correspondant aux TP 1 et TP 2) ne faisaient pas partie des 7 PDFs fournis.

```mermaid
flowchart LR
    A["Sources de données\n(Breast Cancer Wisconsin)"] --> B["Ingestion ETL idempotente\nCSV / JSON / Parquet\n(Cours 2)"]
    B --> C["Validation qualité\nSchéma, règles, IQR, anti-leakage\n(Cours 3)"]
    C --> D["Split stratifié\nTrain / Val / Test\n(Cours 3)"]
    D --> E["Entraînement & Tests CI\nPipeline sklearn + pytest + GitHub Actions\n(Cours 6 - TP 3)"]
    E --> F["MLflow Model Registry\nVersions V1/V2/V3, alias candidate/champion\n(Cours 7 - TP 4)"]
    F --> G["API FastAPI + Docker Compose\n/health, /predict, /docs, /metrics\n(Cours 8 - TP 5)"]
    G --> H["Observabilité & Dérive\nLogs, Prometheus, Grafana, KS/PSI\n(Cours 9 - TP 6)"]
    H --> I["Sécurité & Gouvernance\nSecrets, non-root, Data/Model Cards\n(Cours 10 - TP 7)"]
    H -. "Alerte / labels réels" .-> E
```

---

## 2. Livrable pédagogique — Cours 2 : Conception du pipeline de données

Réponse structurée aux **9 points exigés** (Cours 2, p. 38) :

| # | Exigence | Choix retenu dans ce projet | Justification |
|---|---|---|---|
| 1 | **Problème ML** | Classification binaire supervisée (`0 = malignant`, `1 = benign`) sur *Breast Cancer Wisconsin* (569 observations, 30 variables numériques). | Cas pratique commun des TP 3, TP 4 et TP 5. |
| 2 | **Sources de données** | Dataset intégré `sklearn.datasets.load_breast_cancer()` (source statique reproductible) + simulation de flux de production avec dérive pour TP 6. | Permet une exécution locale et CI 100 % reproductible sans dépendance réseau. |
| 3 | **Formats utilisés** | **CSV** (inspection/échange), **JSON** (format API/événements), **Apache Parquet** (stockage analytique colonnaire compressé). | Démonstration comparative dans `reports/data_quality_report.json` (`raw_formats_comparison`). |
| 4 | **Stratégie d'ingestion** | **ETL** (*Extract -> Transform -> Load*) pour le dataset ML structuré (nettoyage/validation avant chargement dans `data/processed/`). | Contrôles stricts avant exposition aux étapes d'entraînement. |
| 5 | **Mode de traitement** | **Batch** pour l'ingestion/préparation/entraînement périodique ; **temps réel HTTP** pour l'inférence via FastAPI. | Adapté aux volumes et aux besoins de latence du service. |
| 6 | **Système de stockage** | Fichiers **Parquet** versionnés (data lake local / compatible S3/MinIO via DVC) + **SQLite** pour MLflow Tracking & Model Registry (migrable vers PostgreSQL en production). | Léger localement, compatible avec les standards industriels. |
| 7 | **Étapes et dépendances** | `extract` → `deduplicate_idempotent` → `validate_dataset` → `split_stratified` → `save_parquet` → `train` → `validate_model` → `promote` → `drift_check` → `smoke_tests`. | Formalisé dans `pipeline.py` et `dvc.yaml`. |
| 8 | **Outils et rôle** | **Python/Pandas/PyArrow** (ETL), **DVC** (versionnement données & DAG local), **GitHub Actions** (CI), **MLflow** (registre), **FastAPI/Docker** (serving), **Prometheus/Grafana** (monitoring). | Équivalent à grande échelle : **Kafka** (transport/streaming), **Spark** (traitement distribué), **Airflow** (orchestration/planification) — rôles bien distincts. |
| 9 | **Qualité & idempotence** | Clé métier unique `sample_id`, déduplication `drop_duplicates(subset=[sample_id], keep="last")`, tri déterministe, horodatage déterministe, contrôles bloquants et hash SHA-256. | Relancer `python -m src.data_pipeline` produit exactement le même état final sans doublon. |

---

## 3. Passage à grande échelle (Cours 10, p. 16)

Si le projet évoluait vers plusieurs équipes, des millions de lignes et du streaming temps réel :
- **Transport de flux** : Apache Kafka (ingestion continue de mesures capteurs/transactions).
- **Traitement distribué** : Apache Spark (nettoyage et feature engineering sur grands volumes Parquet).
- **Orchestration** : Apache Airflow (DAGs planifiés, retries, alertes, dépendances).
- **Stockage & Feature Store** : Data Lake S3/MinIO + base PostgreSQL pour les métadonnées + Feature Store.
- **Orchestration conteneurs** : Kubernetes (autoscaling, déploiement Canary / Shadow, rollback automatisé).
