# Monitoring, Observabilité et Procédure d'Alerte (Cours 9 — TP 6)

## 1. Les trois piliers de l'observabilité implémentés

| Pilier | Question | Implémentation dans le projet |
|---|---|---|
| **Logs** | Que s'est-il passé ? | Python `logging` structuré dans `app/main.py` : `trace_id`, `method`, `path`, `status`, `latency`. **Aucune donnée personnelle ni feature sensible n'est logguée.** |
| **Métriques** | Combien / à quelle fréquence ? | `prometheus_client` exposé sur `GET /metrics` et collecté toutes les 5s par Prometheus (`monitoring/prometheus.yml`). |
| **Traces** | Où le temps est-il consommé ? | En-tête `X-Trace-Id` généré/propagé sur chaque requête HTTP (corrélable avec les logs). Extension possible vers OpenTelemetry. |

## 2. Tableau récapitulatif des indicateurs et seuils (SLO)

| Indicateur | Métrique / Test | Seuil d'alerte | Sévérité | Action recommandée |
|---|---|---|---|---|
| **Latence P95** | `api_request_duration_seconds` | > 500 ms pendant 1 min | `warning` | Vérifier la charge CPU/mémoire, le chargement du modèle et les appels réseau. |
| **Taux d'erreur 5xx** | `api_requests_total{status=~"5.."}` | > 5 % pendant 1 min | `critical` | Examiner les logs structurés, vérifier la santé du serveur MLflow et le modèle chargé. |
| **Disponibilité** | `up{job="ml-inference-api"}` | == 0 pendant 30 s | `critical` | Vérifier `/health`, le statut du conteneur (`docker compose ps`) et redémarrer/rollback. |
| **Data Drift (KS)** | `scipy.stats.ks_2samp` | `p-value < 0.05` | `medium` | Examiner les variables dérivées et vérifier la qualité des capteurs/entrées. |
| **Data Drift (PSI)** | Population Stability Index | `PSI >= 0.20` | `high` | Lancer une investigation complète (source des données, biais, saisonnalité). |
| **Performance ML** | `F1-score` / `Accuracy` (si labels dispo) | < 0.90 | `high` | Déclencher un réentraînement contrôlé et comparer avec le modèle `champion`. |

## 3. Cycle de traitement d'une alerte (Cours 9, p. 16)

`Détection` → `Notification` → `Investigation` → `Correction` → `Vérification`

1. **Détection** : Prometheus (`monitoring/alert_rules.yml`) ou script `monitoring/drift_detection.py`.
2. **Notification** : Alerte Grafana / CI / rapport JSON (`reports/drift_report.json`).
3. **Investigation** : Consulter les logs (`trace_id`), les distributions dérivées et la qualité des nouvelles données.
4. **Correction** :
   - Si incident technique / régression modèle : **Rollback immédiat** (`python -m src.promote_model --rollback`).
   - Si dérive réelle confirmée avec dégradation : collecte de nouveaux labels et réentraînement contrôlé.
5. **Vérification** : Contrôler le retour sous les seuils SLO (`P95 < 500 ms`, erreurs `< 5 %`, `/health = 200`).

## 4. Question de synthèse : que vérifier avant de réentraîner après un data drift ?

Une dérive statistique (`p-value < 0.05` ou `PSI >= 0.20`) **ne prouve pas à elle seule** que le modèle est devenu mauvais. Avant de réentraîner, il faut vérifier :
1. **L'intégrité des données** : panne de capteur, changement d'unité, bug d'ingestion ou valeurs aberrantes ?
2. **La permanence du phénomène** : variation ponctuelle/saisonnière ou changement durable ?
3. **L'impact réel sur la performance** : collecter des labels réels si possible et mesurer si Accuracy/F1/Recall baissent effectivement.
4. **La pertinence du nouveau modèle** : tout modèle réentraîné doit être comparé au `champion` actuel et passer les seuils de validation avant promotion (`candidate` → `champion`).
