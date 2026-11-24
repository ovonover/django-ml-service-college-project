"""Dump MongoDB products/clickstream to CSV for notebooks and offline fallback."""
import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pymongo import MongoClient

from app import config

PRODUCT_FIELDS = [
    "_id", "name", "description", "category", "tags", "colors", "sizes",
    "price", "rating", "rating_count", "stock", "is_active", "created_at",
]
EVENT_FIELDS = ["user_id", "product_id", "event_type", "session_id", "metadata", "timestamp"]


def _stringify(value):
    if isinstance(value, (list, tuple)):
        return "|".join(str(v) for v in value)
    if isinstance(value, dict):
        return "{}"
    if isinstance(value, datetime):
        return value.isoformat()
    return "" if value is None else value


def _dump(collection: str, fields: list[str], destination: Path) -> None:
    client = MongoClient(config.MONGODB_URI, serverSelectionTimeoutMS=2000, tz_aware=True)
    docs = list(client[config.MONGODB_DATABASE][collection].find())
    rows = []
    for doc in docs:
        doc["_id"] = str(doc.get("_id", ""))
        rows.append({field: _stringify(doc.get(field, "")) for field in fields})
    with destination.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} {collection} docs -> {destination}")


def main() -> None:
    _dump("products", PRODUCT_FIELDS, config.DATA_RAW_DIR / "products.csv")
    _dump("clickstream_events", EVENT_FIELDS, config.DATA_RAW_DIR / "clickstream_events.csv")


if __name__ == "__main__":
    main()