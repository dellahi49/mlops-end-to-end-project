"""Script de vérification API & mesure de latence (moyenne, médiane, P95, P99).

Référence : Cours 8 (TP 5, p. 29-31) et Cours 9 (TP 6, p. 10).
Usage :
    python -m scripts.verify_api                 # teste via TestClient (in-process)
    python -m scripts.verify_api --url http://localhost:8000  # teste un serveur lancé
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import UTC, datetime

import httpx
import numpy as np
from fastapi.testclient import TestClient

from src.config import REPORTS_DIR
from src.data_pipeline import extract_raw_dataset


def benchmark_with_client(client, n_requests: int = 30) -> dict:
    """Exécute les tests fonctionnels et mesure la latence sur N requêtes valides."""
    raw_df, feature_cols = extract_raw_dataset()
    sample = [float(v) for v in raw_df.iloc[0][feature_cols].tolist()]

    # Test 1 : Health check
    health_resp = client.get("/health")
    assert health_resp.status_code == 200, f"/health returned {health_resp.status_code}"

    # Test 2 : Entrée invalide (liste trop courte -> HTTP 422)
    invalid_resp = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})
    assert invalid_resp.status_code == 422, f"Expected 422, got {invalid_resp.status_code}"

    # Test 3 : Entrée de mauvais type -> HTTP 422
    wrong_type_resp = client.post("/predict", json={"features": ["bad"] * 30})
    assert wrong_type_resp.status_code == 422, f"Expected 422, got {wrong_type_resp.status_code}"

    # Test 4 : Mesure de latence sur N requêtes valides
    latencies_ms: list[float] = []
    last_prediction = None
    for _ in range(n_requests):
        start = time.perf_counter()
        resp = client.post("/predict", json={"features": sample})
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        assert resp.status_code == 200, f"/predict returned {resp.status_code}: {resp.text}"
        latencies_ms.append(elapsed_ms)
        last_prediction = resp.json()

    # Test 5 : Endpoint Prometheus /metrics
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "api_requests_total" in metrics_resp.text

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "requests_tested": n_requests,
        "tests": {
            "health_check": health_resp.status_code,
            "invalid_length": invalid_resp.status_code,
            "invalid_type": wrong_type_resp.status_code,
            "valid_prediction": 200,
            "metrics_endpoint": metrics_resp.status_code,
        },
        "sample_prediction": last_prediction,
        "latency_ms": {
            "mean": round(float(statistics.mean(latencies_ms)), 3),
            "median": round(float(statistics.median(latencies_ms)), 3),
            "p95": round(float(np.percentile(latencies_ms, 95)), 3),
            "p99": round(float(np.percentile(latencies_ms, 99)), 3),
            "slo_p95_under_500ms": bool(np.percentile(latencies_ms, 95) < 500.0),
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "api_benchmark.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Vérifie l'API FastAPI et mesure la latence.")
    parser.add_argument("--url", type=str, default=None, help="URL du serveur API (ex: http://localhost:8000)")
    parser.add_argument("--requests", type=int, default=30)
    args = parser.parse_args()

    if args.url:
        with httpx.Client(base_url=args.url, timeout=10.0) as client:
            report = benchmark_with_client(client, n_requests=args.requests)
    else:
        import app.main as api_module

        with TestClient(api_module.app) as client:
            report = benchmark_with_client(client, n_requests=args.requests)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
