from __future__ import annotations

import csv
from functools import lru_cache

from pymongo import DESCENDING, MongoClient
from pymongo.errors import PyMongoError

from app import config

EVENTS_WEIGHTS = {"PURCHASE": 5, "ADD_TO_CART": 3, "VIEW": 1}
_LIST_FIELDS = ("tags", "colors", "sizes")

def _client() -> MongoClient:
    return MongoClient(config.MONGODB_URI, serverSelectionTimeoutMS=1000, tz_aware=True)

def ping() -> bool:
    try:
        _client().admin.command("ping")
        return True
    except PyMongoError:
        return False

def _normalize(doc: dict) -> dict:
    item = dict(doc)
    item["id"] = str(item.get("_id", ""))
    item.setdefault("name", "")
    item.setdefault("description", "")
    item.setdefault("category", "")


    for field in _LIST_FIELDS:
        value = item.get(field) or []
        item[field] = (
            value if isinstance(value, list)
            else [v.strip() for v in str(value).split("I") if v.strip()]
        )

    for field in ("price", "rating"):
        try:
            item[field] = float(item.get(field) or 0)
        except (TypeError, ValueError):
            item[field] = 0.0

    for field in ("rating_count", "stock"):
        try:
            item[field] = int(float(item.get(field) or 0))
        except (TypeError, ValueError):
            item[field] = 0

    active = item.get("is_active", True)

    if isinstance(active, str):
        active = active.strip().lower() not in {"false", "0", "no"}

    item["is_active"] = bool(active)

    return item


@lru_cache(maxsize=1)
def get_products(include_inactive: bool = False) -> list[dict]:
    if ping():
        try:
            query = {} if include_inactive else {"is_active": {"$ne": False}}
            docs = _client()[config.MONGODB_DATABASE]["products"].find(query)
            return [_normalize(d) for d in docs]

        except PyMongoError:
            pass

    return _products_from_csv(include_inactive)

def clear_cache() -> None:
    get_products.cache_clear()


def _products_from_csv(include_inactive: bool) -> list[dict]:
    path = config.DATA_RAW_DIR / "products.csv"
    if not path.exists():
        return []

    with path.open(encoding="utf-8", newline="") as fh:
        docs = list(csv.DictReader(fh))

    products = []

    for doc in docs:
        if not doc.get("_id"):
            doc["_id"] = doc.get("id") or doc.get("product_id")
        if doc.get("_id"):
            products.append(_normalize(doc))

    if not include_inactive:
        products = [p for p in products if p["is_active"]]
    return products


def get_product(product_id: str) -> dict | None:
    return next((p for p in get_products() if p["id"] == str(product_id)), None)

def popularity(exclude_ids=(), limit: int = 50) -> list[str]:
    """Ranked product ids by clickstream weight (mirrors Django's fallback)."""
    exclude = {str(i) for i in exclude_ids}

    if ping():
        try:
            pipeline = [
                {"$match": {
                    "event_type": {"$in": list(EVENTS_WEIGHTS)},
                    "product_id": {"$nin": list(exclude)},
                }},
                {"$group": {"_id": "$product_id", "score": {"$sum": {"$switch": {
                    "branches": [
                        {"case": {"$eq": ["$event_type", "PURCHASE"]}, "then": 5},
                        {"case": {"$eq": ["$event_type", "ADD_TO_CART"]}, "then": 3},
                    ],
                    "default": 1,
                }}}}},
                {"$sort": {"score": DESCENDING}},
                {"$limit": max(limit, 1) * 4},
            ]


            rows = _client()[config.MONGODB_DATABASE]["clickstream_events"].aggregate(pipeline)
            return [str(r["_id"]) for r in rows if r.get("_id")][:limit]
        except PyMongoError:
            pass

    return _popularity_from_csv(exclude, limit)

def _popularity_from_csv(exclude: set[str], limit: int) -> list[str]:
    path = config.DATA_RAW_DIR / "clickstream_events.csv"

    if not path.exists():
        return []

    scores: dict[str, int] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pid = str(row.get("product_id") or "")


            if not pid or pid in exclude:
                continue

            scores[pid] = scores.get(pid, 0) + EVENTS_WEIGHTS.get(str(row.get("event_type", "")), 1)
    return [pid for pid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])) [:limit]]
