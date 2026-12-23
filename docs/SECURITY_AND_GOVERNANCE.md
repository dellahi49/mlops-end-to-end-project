# Sécurité, Gouvernance et Checklist de Validation (Cours 10 — TP 7)

## 1. Gestion des secrets et configuration externalisée
- Aucun secret, mot de passe ou token n'est présent dans le code source, les logs ou le `Dockerfile`.
- Tous les paramètres d'exécution sont externalisés via variables d'environnement ([`src/config.py`](../src/config.py)).
- Un modèle [`.env.example`](../.env.example) est versionné ; le fichier `.env` réel est exclu via [`.gitignore`](../.gitignore).
- Authentification API optionnelle par clé (`API_KEY` via en-tête `X-Api-Key`).
- En production : remplacer `.env` par un coffre-fort de secrets (Vault, GitHub Secrets, Docker Secrets) et effectuer une rotation périodique des clés.

## 2. Contrôle d'accès (RBAC — principe du moindre privilège)

| Rôle | Accès | Responsabilité |
|---|---|---|
| **Data Scientist** | Expériences MLflow, lecture datasets, proposition de versions | Entraînement et évaluation |
| **ML Engineer** | Pipelines CI/CD, validation, promotion `candidate` → `champion`, déploiement | Industrialisation |
| **Administrateur** | Infrastructure Docker/Kubernetes, gestion des secrets et réseaux | Exploitation sécurisée |
| **Auditeur** | Logs, rapports JSON, Data/Model Cards, historique Git | Conformité et traçabilité |
| **Utilisateur API** | Endpoint `POST /predict` uniquement | Consommation du service |

## 3. Sécurité de la chaîne logicielle et du conteneur Docker
- **Dockerfile sécurisé** ([`Dockerfile`](../Dockerfile)) :
  - Image de base minimale maintenue : `python:3.11-slim`.
  - Exécution sous utilisateur **non-root** (`appuser`).
  - `pip install --no-cache-dir` et `COPY --chown=appuser:appuser`.
  - Fichier `.dockerignore` excluant `.git`, `.env`, `mlflow.db`, `tests/`, etc.
  - `HEALTHCHECK` intégré.
- **Audit des dépendances** :
  - Étape `pip-audit -r requirements.txt` intégrée dans [`.github/workflows/ml-tests.yml`](../.github/workflows/ml-tests.yml).
  - Commande recommandée pour scanner l'image Docker une fois construite : `trivy image ml-inference-api:latest`.

## 4. Stratégie de rollback (Cours 7 p. 16 & Cours 10 p. 14)
Lors d'une promotion dans MLflow, l'ancienne version `champion` est automatiquement conservée sous l'alias `previous_champion`.
En cas d'incident (hausse du taux d'erreur, latence excessive, dérive critique) :
```bash
python -m src.promote_model --rollback
```
ou vers une version explicite :
```bash
python -m src.promote_model --rollback --to-version 1
```

## 5. Checklist de validation TP 7 (Cours 10, p. 20)

### Pipeline ML
- [x] Données structurées, contrôlées et traçables (SHA-256 + `dvc.yaml`)
- [x] Prétraitement reproductible sans fuite (`Pipeline` Scikit-learn)
- [x] Entraînement fonctionnel (`src/train.py`, `src/train_register.py`)
- [x] Métriques enregistrées (`reports/metrics.json`, MLflow Tracking)
- [x] Modèle versionné avec alias (`candidate`, `champion`, `previous_champion`)
- [x] Tests automatisés réussis (`pytest -v` + GitHub Actions)

### Déploiement et sécurité
- [x] API FastAPI fonctionnelle (`/`, `/health`, `/predict`, `/metrics`, `/docs`)
- [x] Dockerfile sécurisé (non-root `appuser`) et `compose.yaml` multi-services
- [x] Configuration externalisée (`.env.example`, `.gitignore`)
- [x] Secrets protégés (aucun secret en dur ni dans les logs)
- [x] Logs structurés, métriques Prometheus, dashboard Grafana et détection de dérive KS/PSI
- [x] Documentation complète (Architecture, Plan Qualité, Data Card, Model Card, Monitoring, Sécurité, Rapport TP)
