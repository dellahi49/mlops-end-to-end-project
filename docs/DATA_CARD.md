# Data Card — Breast Cancer Wisconsin (Cours 10, p. 12)

## Origine des données
- **Nom** : Breast Cancer Wisconsin (Diagnostic) Dataset.
- **Source** : Intégré à Scikit-learn (`sklearn.datasets.load_breast_cancer`), issu historiquement de l'Université du Wisconsin (UCI Machine Learning Repository).
- **Propriétaire pédagogique** : Projet MLOps Master MLDS — Université de Nouakchott.

## Méthode de collecte et structure
- **Observations** : 569 échantillons issus de mesures numériques calculées à partir d'images numérisées d'aspirations à l'aiguille fine (FNA) de masses mammaires.
- **Dimensions** : 30 variables explicatives numériques continues (10 caractéristiques morphologiques × `mean`, `error`, `worst`).
- **Clé métier ajoutée** : `sample_id` (`BC-0000` à `BC-0568`) pour garantir l'idempotence et le contrôle d'unicité.

## Variables et labels
- **Features** : `mean_radius`, `mean_texture`, `mean_perimeter`, `mean_area`, ..., `worst_fractal_dimension` (toutes numériques continues >= 0).
- **Variable cible (`target`)** :
  - `0` : `malignant` (212 observations, ~37,3 %)
  - `1` : `benign` (357 observations, ~62,7 %)

## Qualité et biais possibles
- **Complétude** : Aucune valeur manquante dans le jeu de référence (un `SimpleImputer(strategy="median")` est toutefois intégré au pipeline pour la robustesse).
- **Valeurs atypiques** : Certaines variables présentent des queues de distribution importantes signalées par la méthode IQR (`reports/data_quality_report.json`), conservées car potentiellement représentatives de cas sévères réels.
- **Biais de représentativité** : Jeu historique de taille modeste (569 lignes), non représentatif de populations diverses ou d'autres protocoles médicaux modernes.

## Licences, droits et restrictions d'utilisation
- **Usage** : Démonstration académique et pédagogique uniquement (cours MLOps).
- **Restriction critique** : **Ne doit en aucun cas être utilisé pour un diagnostic médical réel ou une prise de décision clinique.**
