# Projet MLOps Complet — Master MLDS (Université de Nouakchott)

![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=github-actions&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-3776AB?logo=python&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Model%20Registry-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Monitoring-Prometheus%20%26%20Grafana-E6522C?logo=prometheus&logoColor=white)

Projet MLOps **unifié de bout en bout** regroupant l'ensemble des travaux pratiques et livrables des **7 cours fournis** (Dr. Cheikh Ahmed Telmoud) autour du cas pratique *Breast Cancer Wisconsin* (`BreastCancerClassifier`).

> **Note de transparence** : les 7 PDFs fournis correspondent aux **Cours 2, 3, 6 (TP 3), 7 (TP 4), 8 (TP 5), 9 (TP 6) et 10 (TP 7)**. Les Cours 4 et 5 (TP 1 et TP 2) n'étaient pas inclus dans les fichiers fournis.
> **Précaution pédagogique** : ce modèle est une démonstration académique et **ne doit pas être utilisé pour un diagnostic médical**.

---

## Architecture globale

```text
Ingestion ETL idempotente (Cours 2)
  └─> Validation qualité, IQR, anti-leakage & split stratifié (Cours 3)
        └─> Pipeline Scikit-learn + pytest + GitHub Actions CI (Cours 6 - TP 3)
              └─> MLflow Model Registry : V1 / V2 / V3, candidate -> champion (Cours 7 - TP 4)
                    └─> API REST FastAPI + Docker Compose sécurisé (Cours 8 - TP 5)
                          └─> Logs structurés, Prometheus, Grafana & Drift KS/PSI (Cours 9 - TP 6)
                                └─> Orchestrateur, Data/Model Cards & Gouvernance (Cours 10 - TP 7)
```

---

## Structure du dépôt

```text
mlops-end-to-end-project/
├── .github/workflows/ml-tests.yml   # CI/CD GitHub Actions (lint + pipeline + pytest + pip-audit)
├── .env.example                     # Configuration externalisée (sans secrets)
├── .dockerignore                    # Exclusion des fichiers sensibles/inutiles
├── Dockerfile                       # Image Python 3.11-slim sécurisée (utilisateur non-root appuser)
├── compose.yaml                     # Orchestration MLflow + FastAPI + Prometheus + Grafana
├── dvc.yaml                         # Pipeline reproductible DVC (Cours 3)
├── params.yaml                      # Paramètres centralisés
├── pipeline.py                      # Orchestrateur complet de bout en bout (Cours 10 - TP 7)
├── requirements.txt                 # Dépendances d'exécution
├── requirements-dev.txt             # Dépendances de test & audit
├── src/
│   ├── config.py                    # Configuration via variables d'environnement
│   ├── data_pipeline.py             # Cours 2 : ETL idempotent CSV / JSON / Parquet
│   ├── data_quality.py              # Cours 3 : schéma, complétude, unicité, IQR, anti-leakage
│   ├── model.py                     # Cours 6 (TP 3) : load_data, build_model, get_data_split
│   ├── train.py                     # Cours 6 (TP 3) : entraînement local & metrics.json
│   ├── train_register.py            # Cours 7 (TP 4) : enregistrement MLflow multi-versions
│   ├── validate_model.py            # Cours 7 (TP 4) : seuils >= 0.90 & alias `candidate`
│   └── promote_model.py             # Cours 7 (TP 4) : promotion `champion` & rollback
├── app/
│   ├── main.py                      # Cours 8 & 9 : FastAPI + logs + Prometheus /metrics
│   └── schemas.py                   # Validation Pydantic (30 features numériques finies)
├── monitoring/
│   ├── prometheus.yml               # Scrape /metrics toutes les 5s
│   ├── alert_rules.yml              # Règles d'alerte (P95 > 500ms, 5xx > 5%, API down)
│   ├── drift_detection.py           # Simulation drift + test KS + PSI + Jensen-Shannon
│   └── grafana/provisioning/        # Datasource Prometheus & dashboard préconfiguré
├── scripts/
│   ├── verify_api.py                # Tests HTTP (200/422/metrics) & benchmark latence P50/P95/P99
│   └── run_mlflow_demo.py           # Démonstration V1 -> V2 -> rollback -> V2
├── tests/                           # Suite complète pytest (données, modèle, perf, API, drift)
├── reports/                         # Preuves d'exécution JSON générées automatiquement
└── docs/                            # Documentation complète & rapport TP
```

---

## Installation rapide

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements-dev.txt
```

Copier la configuration d'exemple :
```bash
cp .env.example .env
```

---

## Exécution étape par étape (chaque TP)

### 1. Pipeline complet en une commande (Cours 10 — TP 7)
```bash
python pipeline.py
```

### 2. Data Engineering & Qualité (Cours 2 & Cours 3)
```bash
python -m src.data_pipeline
```
Génère les données en CSV, JSON et Parquet, vérifie l'idempotence, valide les règles qualité et crée `reports/data_quality_report.json`.

### 3. Entraînement & Tests CI (Cours 6 — TP 3)
```bash
python -m src.train
pytest -v
```

### 4. MLflow Model Registry (Cours 7 — TP 4)
```bash
# Entraîner et enregistrer au moins 2 versions
python -m src.train_register --c-value 0.1 --max-iter 500 --run-name v1_baseline
python -m src.train_register --c-value 1.0 --max-iter 1000 --run-name v2_regularized

# Valider et attribuer l'alias `candidate`
python -m src.validate_model --version 2

# Promouvoir `candidate` -> `champion` (sauvegarde `previous_champion`)
python -m src.promote_model --require-improvement

# En cas d'incident : rollback instantané
python -m src.promote_model --rollback

# Interface graphique MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 5. Détection de dérive (Cours 9 — TP 6)
```bash
python -m monitoring.drift_detection
```
Génère `reports/drift_report.json` (Breast Cancer) et `reports/drift_report_weather.json` (exemple exact `temperature`/`humidity` du Cours 9, p. 22–23).

### 6. API FastAPI & Benchmark (Cours 8 — TP 5)
```bash
# Vérification et benchmark latence (in-process)
python -m scripts.verify_api

# OU lancer le serveur localement
uvicorn app.main:app --host 0.0.0.0 --port 8000
# Documentation interactive : http://localhost:8000/docs
# Métriques Prometheus     : http://localhost:8000/metrics
```

Exemple de requête `POST /predict` :
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[17.99,10.38,122.8,1001.0,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019.0,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189]}'
```

### 7. Déploiement multi-conteneurs Docker Compose (Cours 8 & Cours 9)
```bash
docker compose up --build -d
docker compose ps
```
Services exposés :
- **FastAPI** : `http://localhost:8000` (`http://localhost:8000/docs`, `/health`, `/metrics`)
- **MLflow UI** : `http://localhost:5000`
- **Prometheus** : `http://localhost:9090`
- **Grafana** : `http://localhost:3000` (`admin` / `admin` par défaut, à changer via `.env` en production)

> Important (Cours 8, p. 25) : si vous démarrez un serveur MLflow dédié avec Docker Compose, réenregistrez le modèle sur `MLFLOW_TRACKING_URI=http://localhost:5000` avant d'appeler `/predict`.

Arrêter les services :
```bash
docker compose down
```

---

## Résultats vérifiés (dernière exécution)

| Étape | Indicateur | Résultat |
|---|---|---|
| **Cours 2 & 3 — Données** | Idempotence / Doublons / Leakage | ✅ `569` lignes, `0` doublon, `0` null, `0` overlap |
| **Cours 6 — Tests CI** | `ruff check` & `pytest -v` | ✅ `0` erreur lint, **21 passed / 0 failed** |
| **Cours 7 — MLflow** | V1 (`C=0.1`) / V2 (`C=1.0`, **`champion`**) / V3 (`C=5.0`, **`candidate`**) | ✅ F1 = `0.9793` / **`0.9861`** / `0.9861` |
| **Cours 8 — API FastAPI** | `/health`, `/predict` (200/422), `/metrics` | ✅ Latence P50 `10.7 ms`, **P95 `15.8 ms`** (SLO `< 500 ms`) |
| **Cours 9 — Data Drift** | Test KS + PSI + Jensen-Shannon | ✅ `2/2` (scénario météo cours) & `5/30` (Breast Cancer) détectés |
| **Cours 10 — Pipeline** | `python pipeline.py` | ✅ `SUCCESS` (`reports/pipeline_manifest.json`) |

---

## Documentation détaillée

- [Architecture Data Engineering & MLOps (Cours 2 & 10)](docs/ARCHITECTURE.md)
- [Plan de contrôle qualité des données (Cours 3)](docs/DATA_QUALITY_PLAN.md)
- [Data Card (Cours 10)](docs/DATA_CARD.md)
- [Model Card (Cours 10)](docs/MODEL_CARD.md)
- [Monitoring, alertes et dérive (Cours 9)](docs/MONITORING_AND_ALERTING.md)
- [Sécurité, gouvernance et checklist TP 7 (Cours 10)](docs/SECURITY_AND_GOVERNANCE.md)
- [Rapport technique complet et réponses aux questions de synthèse](docs/RAPPORT_TP.md)
