"""Generate reproducible synthetic data for offline development."""
import csv
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402

SEED = 42
N_PRODUCTS = 60
N_USERS = 200
N_EVENTS = 4000

CATEGORIES = ["Tops", "Bottoms", "Outerwear", "Dresses", "Shoes", "Accessories"]
TAGS = ["cotton", "linen", "denim", "wool", "sale", "new", "casual", "formal"]
COLORS = ["Black", "White", "Blue", "Beige", "Red", "Green"]
SIZES = ["XS", "S", "M", "L", "XL"]
EVENT_TYPES = ["VIEW", "VIEW", "VIEW", "ADD_TO_CART", "PURCHASE", "SEARCH"]

FEATURES = [
    "tenure_days", "total_orders", "days_since_last_order", "total_spend",
    "avg_order_value", "sessions_last_30d", "views_last_30d", "device_count",
]


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {path}")


def main() -> None:
    rng = np.random.default_rng(SEED)
    now = datetime.now(timezone.utc)

    # --- products (same shape as the MongoDB 'products' collection) ---
    products = []
    for i in range(1, N_PRODUCTS + 1):
        products.append({
            "_id": f"P{i:04d}",
            "name": f"Clothing Item {i}",
            "description": f"A comfortable {rng.choice(CATEGORIES).lower()} piece for everyday wear.",
            "category": rng.choice(CATEGORIES),
            "tags": "|".join(rng.choice(TAGS, 3, replace=False)),
            "colors": "|".join(rng.choice(COLORS, 2, replace=False)),
            "sizes": "|".join(rng.choice(SIZES, 4, replace=False)),
            "price": round(float(rng.uniform(15, 200)), 2),
            "rating": round(float(rng.uniform(2.5, 5.0)), 2),
            "rating_count": int(rng.integers(0, 200)),
            "stock": int(rng.integers(0, 60)),
            "is_active": "True",
            "created_at": (now - timedelta(days=int(rng.integers(1, 365)))).isoformat(),
        })
    _write_csv(config.DATA_RAW_DIR / "products.csv", products, list(products[0]))

    # --- clickstream (same shape as MongoDB 'clickstream_events') ---
    events = []
    for _ in range(N_EVENTS):
        event_type = str(rng.choice(EVENT_TYPES))
        events.append({
            "user_id": int(rng.integers(1, N_USERS + 1)),
            "product_id": "" if event_type == "SEARCH" else f"P{int(rng.integers(1, N_PRODUCTS + 1)):04d}",
            "event_type": event_type,
            "session_id": f"S{int(rng.integers(1, 500)):04d}",
            "metadata": "{}",
            "timestamp": (now - timedelta(days=int(rng.integers(0, 60)),
                                          hours=int(rng.integers(0, 24)))).isoformat(),
        })
    _write_csv(config.DATA_RAW_DIR / "clickstream_events.csv", events, list(events[0]))

    # --- churn training data (exact feature keys from features.py) ---
    customers = []
    for user_id in range(1, N_USERS + 1):
        tenure_days = int(rng.integers(1, 1500))
        total_orders = int(rng.integers(0, 60))
        since_last = int(rng.integers(0, min(tenure_days, 365) + 1))
        total_spend = round(float(rng.uniform(0, 3000)), 2)
        avg_order = round(total_spend / total_orders, 2) if total_orders else 0.0
        sessions = int(rng.integers(0, 40))
        views = int(rng.integers(0, 300))
        devices = int(rng.integers(1, 5))
        score = (
            -1.2 + 0.01 * since_last - 0.001 * tenure_days
            - 0.02 * total_orders - 0.002 * sessions
            + 0.003 * views + 0.15 * devices
        )
        probability = 1 / (1 + np.exp(-score))
        row = {
            "user_id": user_id,
            "tenure_days": tenure_days,
            "total_orders": total_orders,
            "days_since_last_order": since_last,
            "total_spend": total_spend,
            "avg_order_value": avg_order,
            "sessions_last_30d": sessions,
            "views_last_30d": views,
            "device_count": devices,
            "churned": int(rng.random() < probability),
        }
        customers.append(row)
    _write_csv(config.DATA_PROCESSED_DIR / "customers.csv",
               customers, ["user_id"] + FEATURES + ["churned"])


if __name__ == "__main__":
    main()