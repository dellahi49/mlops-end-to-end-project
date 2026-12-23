"""Démonstration complète du cycle de vie MLflow Model Registry (Cours 7 — TP 4)."""

from __future__ import annotations

import json

from src.promote_model import promote_candidate_to_champion, rollback_champion
from src.train_register import train_and_register
from src.validate_model import validate_model_version


def main() -> None:
    print("1) Enregistrement de V1 (C=0.1, max_iter=500)...")
    v1 = train_and_register(c_value=0.1, max_iter=500, run_name="demo_v1")
    val1 = validate_model_version(version=v1["version"])
    promo1 = promote_candidate_to_champion() if val1["passed"] else {"promoted": False}

    print("2) Enregistrement de V2 (C=1.0, max_iter=1000)...")
    v2 = train_and_register(c_value=1.0, max_iter=1000, run_name="demo_v2")
    val2 = validate_model_version(version=v2["version"])
    promo2 = promote_candidate_to_champion() if val2["passed"] else {"promoted": False}

    print("3) Simulation de rollback vers la version précédente...")
    rb = rollback_champion() if promo2.get("promoted") else {"rolled_back": False}

    print("4) Restauration de V2 comme champion...")
    if rb.get("rolled_back"):
        promote_candidate_to_champion()

    print(json.dumps({"v1": v1, "v2": v2, "promo1": promo1, "promo2": promo2, "rollback": rb}, indent=2))


if __name__ == "__main__":
    main()
