from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd

from app import config

FEATURES = [
    "tenure_days",
    "total_orders",
    "days_since_last_order",
    "total_spend",
    "avg_order_value",
    "sessions_last_30d",
    "views_last_30d",
    "device_count",
]

@lru_cache(maxsize=1)
def load_model() -> dict:
    if not config.CHURN_MODEL_PATH.exists():
        raise FileNotFoundError("Churn model not found. Run: python scripts/train_churn.py")

    return joblib.load(config.CHURN_MODEL_PATH)

def is_loaded() -> bool:
    return config.CHURN_MODEL_PATH.exists()


def risk_level(probability: float) -> str:
    """ Uppercase to match analytics.models.ChurnPrediction.RISK_CHOICES."""

    if probability >= 0.66:
        return "HIGH"
    if probability >= 0.33:
        return "MEDIUM"
    return "LOW"

def predict(rows: list[dict]) -> list[dict]:
    artifact = load_model()
    model = artifact["model"]

    features = artifact.get("features", FEATURES)
    frame = pd.DataFrame(
        [{name: row.get(name, 0) for name in features} for row in rows]
    )[features]

    probabilities = model.predict_proba(frame)[: , 1]
    return [
        {
            "user_id": row["user_id"],
            "churn_probability": round(float(prob), 4),
            "risk_level": risk_level(float(prob)),
        }
        for row, prob in zip(rows, probabilities)
    ]


def metrics() -> dict:
    if not config.CHURN_METRICS_PATH.exists():
        return {}

    return json.loads(config.CHURN_METRICS_PATH.read_text(encoding="utf-8"))