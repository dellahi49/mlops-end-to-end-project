# Model Card — `BreastCancerClassifier` (Cours 10, p. 12)

## Identification
- **Nom du modèle** : `BreastCancerClassifier` (MLflow Model Registry)
- **Alias principal** : `champion` (version promue après validation)
- **Alias d'évaluation** : `candidate` (version validée en attente de promotion)
- **Type de modèle** : Pipeline Scikit-learn :
  1. `SimpleImputer(strategy="median")`
  2. `StandardScaler()`
  3. `LogisticRegression(max_iter=1000, random_state=42)`

## Objectif et cas d'usage
- **Objectif** : Illustrer la chaîne MLOps complète (préparation idempotente, validation qualité, CI/CD, registre MLflow, API FastAPI conteneurisée, monitoring Prometheus et détection de dérive).
- **Hors périmètre** : Diagnostic médical réel, aide à la décision clinique, triage hospitalier.

## Données d'entraînement et d'évaluation
- **Dataset** : Breast Cancer Wisconsin (569 lignes, 30 features numériques).
- **Séparation** : Stratifiée (`64% train / 16% val / 20% test`, `random_state=42`).
- **Anti-leakage** : Le `SimpleImputer` et le `StandardScaler` sont ajustés exclusivement sur les données d'entraînement.

## Métriques d'évaluation
Les résultats réels obtenus à la dernière exécution sont disponibles dans :
- [`reports/metrics.json`](../reports/metrics.json) (évaluation locale)
- [`reports/model_comparison.json`](../reports/model_comparison.json) (comparaison multi-versions MLflow V1 / V2 / V3)

Seuils minimaux d'acceptation (Cours 7 — TP 4) :
- `accuracy >= 0.90`
- `f1_score >= 0.90`

## Limites connues
- Jeu de données de petite taille (569 exemples) : sensibilité possible aux variations d'échantillonnage.
- Modèle linéaire (régression logistique) : suppose une séparation linéaire après standardisation.
- En contexte médical réel, le coût d'un **faux négatif** (classe `0 = malignant` prédite à tort `1 = benign`) est critique et imposerait un réglage spécifique du seuil de probabilité et du Recall.
- Les tests de dérive statistique (KS / PSI) ne mesurent pas la dégradation réelle sans retour des vrais labels.

## Conditions d'utilisation
- Modèle chargé exclusivement via l'alias MLflow `models:/BreastCancerClassifier@champion`.
- Toute mise à jour de version doit passer par `validate_model.py` puis une revue avant exécution de `promote_model.py`.
- **Avertissement** : Ce modèle est strictement pédagogique et ne constitue pas un dispositif médical.
