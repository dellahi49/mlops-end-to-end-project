# Plan de Contrôle Qualité des Données (Cours 3)

## 1. Grille minimale de contrôle qualité avant entraînement (Cours 3, p. 45)

Implémentée dans [`src/data_quality.py`](../src/data_quality.py) et exécutée automatiquement dans [`src/data_pipeline.py`](../src/data_pipeline.py) ainsi que dans [`tests/test_data.py`](../tests/test_data.py).

| Catégorie | Contrôle défini | Implémentation | Résultat attendu |
|---|---|---|---|
| **Schéma** | Colonnes obligatoires (`sample_id`, 30 features numériques, `target`), types numériques stricts. | `validate_dataset()` | Structure conforme, erreur bloquante si colonne absente ou non numérique. |
| **Complétude** | Taux de valeurs manquantes par colonne < 5 % ; aucun null sur `sample_id` ni `target`. | `validate_dataset()` + `SimpleImputer` (fit sur train uniquement) | 0 null sur les clés et la cible ; seuil documenté. |
| **Unicité** | Unicité de la clé métier `sample_id` (et `(parcel_id, season)` dans la règle agricole). | `deduplicate_idempotent()` + contrôle `df.duplicated()` | 0 doublon non justifié. |
| **Validité** | Valeurs finies (pas d'`inf`/`-inf`), mesures physiques >= 0, `target` ∈ `{0, 1}`. | `validate_dataset()` + Pydantic `PredictionRequest` en inférence | Aucune valeur invalide ou hors domaine. |
| **Cohérence** | Cohérence des types, unités homogènes, horodatage ISO-8601. | `sanitize_feature_names()` + validation métier | Règles métier respectées. |
| **Anomalies** | Détection statistique par méthode IQR : $L_{\min} = Q_1 - 1.5 \times IQR$, $L_{\max} = Q_3 + 1.5 \times IQR$. | `detect_outliers_iqr()` | Valeurs extrêmes **signalées** dans le rapport JSON (jamais supprimées aveuglément). |
| **Data Leakage** | Zéro chevauchement d'entités entre train / val / test ; `SimpleImputer` et `StandardScaler` ajustés uniquement sur `X_train` via `sklearn.pipeline.Pipeline`. | `check_no_entity_leakage()` + `src/model.py` | 0 overlap (`train_val=0`, `train_test=0`, `val_test=0`). |
| **Échantillonnage** | Split stratifié (`64% train / 16% val / 20% test`) préservant les proportions des classes. | `split_dataset_stratified()` | Distribution des classes conservée dans chaque ensemble. |
| **Traçabilité** | Empreinte SHA-256 des fichiers Parquet, date d'exécution, version de code Git, configuration `params.yaml` et pipeline `dvc.yaml`. | `compute_file_sha256()` + `reports/data_quality_report.json` + `reports/pipeline_manifest.json` | Dataset exactement identifiable et reproductible. |

## 2. Workflow de validation avant entraînement (Cours 3, p. 43)

```mermaid
flowchart LR
    A["Dataset brut"] --> B["Validation du schéma"]
    B --> C["Contrôles métier\n& complétude"]
    C --> D["Déduplication\nidempotente"]
    D --> E["Détection anomalies\n(IQR)"]
    E --> F["Split stratifié\ntrain / val / test"]
    F --> G["Contrôle anti-leakage"]
    G --> H["Dataset validé\n(Parquet + SHA-256)"]
```

## 3. Data Lineage (Traçabilité des données)

Pour chaque exécution de `pipeline.py`, on retrouve dans `reports/pipeline_manifest.json` et `reports/data_quality_report.json` :
- La source exacte du dataset (`breast_cancer_wisconsin`).
- L'empreinte SHA-256 du fichier `data/raw/breast_cancer_raw.parquet`.
- Le nombre de lignes avant/après déduplication et dans chaque split.
- Le commit Git exact ayant exécuté les transformations.
- L'identifiant du `run_id` MLflow et la version du modèle enregistré.

## 4. Gestion des versions avec Git et DVC (Cours 3, p. 36-37)

- **Git** versionne le code source, les tests, les configurations (`params.yaml`, `dvc.yaml`), la documentation et les métriques JSON.
- **DVC** (décrit dans [`dvc.yaml`](../dvc.yaml)) gère le suivi des gros fichiers de données et la reproduction du DAG (`dvc repro`) sans polluer l'historique Git.
- Les fichiers bruts/intermédiaires générés sont ignorés par `.gitignore` pour garder un dépôt léger et propre.
