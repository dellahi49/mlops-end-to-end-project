# Rapport Technique Complet — Projet MLOps Unifié

**Master MLDS — Département Informatique — Faculté des Sciences et Techniques — Université de Nouakchott**
*(Cours de Dr. Cheikh Ahmed Telmoud)*

> **Périmètre exact analysé** : les **7 PDFs fournis** couvrent les **Cours 2, 3, 6 (TP 3), 7 (TP 4), 8 (TP 5), 9 (TP 6) et 10 (TP 7)**.
> Les Cours 4 et 5 (TP 1 et TP 2) n'étaient pas inclus dans les fichiers fournis.

---

## 1. Correspondance Cours / TPs → Implémentation dans ce dépôt

| Cours / TP | Thème | Fichiers principaux implémentés |
|---|---|---|
| **Cours 2** | Data Engineering : ingestion, formats, pipelines, idempotence | `src/data_pipeline.py`, `tests/test_data_pipeline.py`, `docs/ARCHITECTURE.md` |
| **Cours 3** | Qualité, préparation, anti-leakage, gouvernance, DVC | `src/data_quality.py`, `dvc.yaml`, `params.yaml`, `tests/test_data.py`, `docs/DATA_QUALITY_PLAN.md` |
| **Cours 6 — TP 3** | CI/CD/CT, tests automatisés pytest & GitHub Actions | `src/model.py`, `src/train.py`, `tests/test_model.py`, `tests/test_performance.py`, `.github/workflows/ml-tests.yml` |
| **Cours 7 — TP 4** | MLflow Model Registry, versionnement, validation & alias | `src/train_register.py`, `src/validate_model.py`, `src/promote_model.py`, `scripts/run_mlflow_demo.py` |
| **Cours 8 — TP 5** | API FastAPI, Pydantic, Docker & Docker Compose | `app/main.py`, `app/schemas.py`, `Dockerfile`, `compose.yaml`, `scripts/verify_api.py`, `tests/test_api.py` |
| **Cours 9 — TP 6** | Monitoring, observabilité, Prometheus, Grafana & Data Drift | `app/main.py` (`/metrics`), `monitoring/prometheus.yml`, `monitoring/alert_rules.yml`, `monitoring/drift_detection.py`, `monitoring/grafana/`, `docs/MONITORING_AND_ALERTING.md` |
| **Cours 10 — TP 7** | Pipeline de bout en bout, sécurité, gouvernance & synthèse | `pipeline.py`, `.env.example`, `Dockerfile` (non-root), `docs/DATA_CARD.md`, `docs/MODEL_CARD.md`, `docs/SECURITY_AND_GOVERNANCE.md`, `reports/pipeline_manifest.json` |

---

## 2. Réponses exactes aux questions de synthèse de chaque cours

### Cours 2 — Data Engineering
- **Dans quel cas préférer ETL à ELT ?** Lorsque les données sont très structurées, nécessitent des contrôles stricts avant chargement (comme ici avant d'alimenter un entraînement ML) ou que la destination est peu puissante.
- **Pourquoi Parquet est-il adapté au Big Data ?** Format binaire colonnaire : compression efficace, lecture sélective des colonnes et conservation explicite du schéma et des types.
- **Airflow vs Spark vs Kafka ?** **Airflow** orchestre (*quand et dans quel ordre exécuter*), **Spark** traite (*calcul distribué sur grands volumes*), **Kafka** transporte (*flux d'événements en streaming*).
- **Pourquoi l'idempotence est-elle importante ?** Pour pouvoir relancer une tâche après incident sans créer de doublons ni corrompre les métriques (*même entrée + même contexte = même état final*).

### Cours 3 — Qualité et gouvernance des données
- **Une valeur extrême est-elle nécessairement une erreur ?** Non : la méthode IQR signale des observations atypiques qui peuvent correspondre à un phénomène réel (ex. cas clinique sévère ou événement climatique exceptionnel). Elles doivent être examinées avant toute suppression.
- **Pourquoi ajuster l'imputation et le scaling uniquement sur `train` ?** Pour éviter le **preprocessing leakage** : les statistiques du jeu de test ne doivent jamais influencer l'apprentissage.
- **Différence entre Git et DVC ?** Git versionne le code, les scripts, les configurations et les petits fichiers texte ; DVC versionne les gros datasets, artefacts binaires et pipelines via des métadonnées liées aux commits Git.

### Cours 6 (TP 3) — CI/CD/CT
- **Comment garantir qu'une modification du code ne dégrade pas la qualité d'un système ML ?** En combinant un workflow Git par branches / Pull Requests avec des tests automatisés `pytest` (unitaires, données, forme des prédictions, seuils de performance) exécutés systématiquement dans GitHub Actions avant toute fusion dans `main`. Un pipeline CI réussi reste toutefois complémentaire de la validation métier et du monitoring.

### Cours 7 (TP 4) — Model Registry
- **Pourquoi est-il préférable de charger un modèle par alias (`models:/BreastCancerClassifier@champion`) plutôt que par numéro de version ?** L'alias découple l'application de production du numéro de version technique : on peut promouvoir une nouvelle version validée (ou effectuer un **rollback** vers `previous_champion`) sans modifier ni redéployer le code de l'API.
- **Comment garantir qu'un modèle enregistré est réellement prêt pour la production ?** Par des critères d'acceptation définis à l'avance (performance, qualité des données, robustesse, fiabilité, latence, conformité), une validation automatisée avant attribution de `candidate`, une comparaison avec `champion`, une approbation contrôlée, une traçabilité complète (code, données, paramètres) et une surveillance continue après déploiement.

### Cours 8 (TP 5) — FastAPI & Conteneurisation
- **Différences entre exécuter le modèle dans un notebook et via une API conteneurisée ?** Le notebook dépend de l'environnement local et n'est pas directement exploitable par une application. L'API conteneurisée expose un contrat HTTP/JSON standard validé (Pydantic), documenté (`/docs`), isolé et reproductible (Docker + versions fixées), testable (`/health`, HTTP 422/503), mesurable (latence, disponibilité) et déployable de manière cohérente via Docker Compose.

### Cours 9 (TP 6) — Monitoring & Détection de dérive
- **Que vérifier avant de décider de réentraîner après un data drift ?** (1) La qualité et l'intégrité des nouvelles données (bug d'ingestion, capteur défaillant ?), (2) la durabilité du changement, (3) l'impact réel sur la performance prédictive via des labels réels dès qu'ils sont disponibles, (4) la comparaison stricte entre la nouvelle version candidate et le modèle `champion` avant toute promotion.

### Cours 10 (TP 7) — Sécurité, Gouvernance & Synthèse
- **Architecture de maturité atteinte** : Niveau 2 → 3 pédagogique (pipeline automatisé reproductible, tests CI, registre versionné avec alias, conteneur sécurisé non-root, observabilité Prometheus/Grafana, détection de dérive KS/PSI, gouvernance par Data/Model Cards et manifeste de traçabilité).

---

## 3. Preuves d'exécution et résultats mesurés

### A. Pipeline de données & formats (Cours 2 & Cours 3)
- **Idempotence vérifiée** : `true` (`569` lignes uniques, `0` doublon, `0` valeur manquante, `0` chevauchement entre `train=364` / `val=91` / `test=114`).
- **Comparaison des formats bruts** (`data/raw/`) :
  - `CSV` : `141 323` octets
  - `JSON` : `473 674` octets
  - `Parquet` : `148 436` octets (schéma typé explicite, empreinte SHA-256 : `86b07534...075ac`)
- **Anomalies IQR signalées** : `608` drapeaux sur les 30 variables (conservés car potentiellement représentatifs de cas sévères).

### B. Cycle de vie MLflow Model Registry (Cours 7 — TP 4)

| Version | Run name | Hyperparamètres | Accuracy | Precision | Recall | F1-score | ROC-AUC | Alias / Statut |
|---|---|---|---|---|---|---|---|---|
| **v1** | `v1_baseline_C0.1` | `C=0.1, max_iter=500` | `0.9737` | `0.9726` | `0.9861` | `0.9793` | `0.9957` | Validée (`previous_champion`) |
| **v2** | `v2_regularized_C1.0` | `C=1.0, max_iter=1000` | `0.9825` | `0.9861` | `0.9861` | `0.9861` | `0.9954` | Validée & promue (**`champion`**) |
| **v3** | `v3_candidate_C5.0` | `C=5.0, max_iter=1000` | `0.9825` | `0.9861` | `0.9861` | `0.9861` | `0.9950` | Validée (**`candidate`**) |

*(Seuils de validation : `Accuracy >= 0.90` et `F1-score >= 0.90`.)*

### C. API FastAPI & Benchmark de latence (Cours 8 — TP 5)
- `/health` → **HTTP 200** (`healthy`, modèle chargé depuis `models:/BreastCancerClassifier@champion`)
- `/predict` valide → **HTTP 200** (`prediction=0, label="malignant", probability=1.0`)
- `/predict` liste trop courte / mauvais type → **HTTP 422**
- `/metrics` → **HTTP 200** (métriques Prometheus exposées)
- **Latence mesurée sur 30 requêtes** : moyenne `11.90 ms`, médiane `10.68 ms`, **P95 `15.81 ms`** (SLO `< 500 ms` ✅), P99 `28.19 ms`.

### D. Détection de dérive (Cours 9 — TP 6)
- **Scénario exact du cours (`temperature` / `humidity`)** : `2/2` variables en dérive (`HIGH`) :
  - `temperature` : moy. `27.91` → `35.13`, `KS=0.7170`, `p=0.0`, `PSI=3.0487`, `JS=0.5787`
  - `humidity` : moy. `59.35` → `47.99`, `KS=0.4890`, `p=0.0`, `PSI=1.4005`, `JS=0.4072`
- **Scénario Breast Cancer Wisconsin** : `5/30` variables dérivées détectées avec succès (`global_drift_alert = true`).

### E. Qualité logicielle & CI (Cours 6 — TP 3 & Cours 10 — TP 7)
- `ruff check` : **0 erreur** (`All checks passed!`)
- `pytest -v` : **21 passed, 0 failed**
- `pipeline.py` : **SUCCESS** (manifeste généré dans `reports/pipeline_manifest.json`)

### F. Fichiers de preuve versionnés (`reports/`)
- `reports/data_quality_report.json` — comparaison CSV/JSON/Parquet + résultats des contrôles qualité et anti-leakage
- `reports/metrics.json` — métriques test du modèle Scikit-learn
- `reports/model_comparison.json` — comparaison V1 / V2 / V3 enregistrées dans MLflow Model Registry
- `reports/drift_report.json` — détection de dérive KS / PSI / Jensen-Shannon sur Breast Cancer
- `reports/drift_report_weather.json` — reproduction exacte de l'exemple `temperature`/`humidity` du Cours 9
- `reports/api_benchmark.json` — vérification HTTP (`/health`, `/predict` 200/422, `/metrics`) et latence (moyenne, médiane, P95, P99)
- `reports/smoke_test_report.json` — tests de fumée automatisés de l'API
- `reports/pipeline_manifest.json` — manifeste complet de traçabilité (Git commit, SHA-256, Python, versions MLflow)

> **Précaution pédagogique** : ce projet et le modèle `BreastCancerClassifier` sont des démonstrations académiques et **ne constituent en aucun cas un dispositif médical**.
