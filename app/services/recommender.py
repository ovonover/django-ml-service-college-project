from __future__ import annotations

from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app import config

_INDEX = None


def _product_text(product: dict) -> str:
    parts = [
        str(product.get("name") or ""),
        str(product.get("description") or ""),
        str(product.get("category") or ""),
        " ".join(str(t) for t in (product.get("tags") or [])),
        " ".join(str(c) for c in (product.get("colors") or [])),
    ]

    return " ".join(parts).strip() or "product"

class Recommender:
    def __init__(self, products: list[dict], similarity: np.ndarray, built_at: str, model_version: str) -> None:
        self.products = products
        self.product_ids = [str(p["id"]) for p in products]
        self.similarity = similarity
        self.built_at = built_at
        self.model_version = model_version
        self._index = {pid: i for i, pid in enumerate(self.product_ids)}

    @classmethod
    def build(cls, products: list[dict], model_version: str = "1.0.0") -> "Recommender":
        products = [p for p in products if p.get("id")]
        built_at = datetime.now(timezone.utc).isoformat()

        if not products:
            return cls([], np.zeros((0, 0)), built_at, model_version)

        texts = [_product_text(p) for p in products]

        vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )

        matrix = vectorizer.fit_transform(texts)
        similarity = cosine_similarity(matrix)

        np.fill_diagonal(similarity, 0.0)


        return cls(products, similarity, built_at, model_version)



    def save(self, path=None) -> None:
        joblib.dump({
            "products": self.products,
            "similarity": self.similarity,
            "built_at": self.built_at,
            "model_version": self.model_version,
        }, path or config.RECOMMENDER_INDEX_PATH)

    @classmethod
    def load(cls, path=None) -> "Recommender":
        data = joblib.load(path or config.RECOMMENDER_INDEX_PATH)

        return cls(data["products"], data["similarity"], data.get("built_at", ""), data.get("model_version", ""))


    def similar_product_ids(self, product_id: str, k: int, exclude_ids=()) -> list[str]:
        idx = self._index.get(str(product_id))

        if idx is None:
            return []

        blocked = {str(i) for i in exclude_ids}
        scores = self.similarity[idx].copy()

        for i, pid in enumerate(self.product_ids):
            if i == idx or pid in blocked or not np.isfinite(scores[i]):
                scores[i] = -np.inf

        return [self.product_ids[i] for i in np.argsort(-scores)[:k] if scores[i] > 0]    


    def recommend(self, recent_id=(), preferred_categories=(), exclude_ids=(), popularity_ids=(), k: int = 8) -> list[str]:

        if not self.product_ids:
            return []

        scores  = np.zeros(len(self.product_ids), dtype=float)

        # Recency-weighted similarity to what the user just viewed.
        for rank, pid in enumerate(recent_id):
            idx = self._index.get(str(pid))

            if idx is not None:
                scores += self.similarity[idx] * (1.0 / (rank + 1))

        # Preferred-category boost. 
        wanted = {str(c).strip().lower() for c in preferred_categories if str(c).strip()}

        if wanted:
            for i, product in enumerate(self.products):
                if str(product.get("category") or "").strip().lower() in wanted:
                    scores[i] += 0.1


        # Small popularity tie-breaker.
        for rank, pid in enumerate(popularity_ids):
            idx = self._index.get(str(pid))

            if idx is not None:
                scores[idx] += 0.05 / (rank + 1)

        blocked = {str(i) for i in list(exclude_ids) + list(recent_id)}
        for i, pid in enumerate(self.product_ids):
            if pid in blocked:
                scores[i] = -np.inf

        result = [self.product_ids[i] for i in np.argsort(-scores) if np.isfinite(scores[i])][:k]


        if len(result) < k:
            for pid in popularity_ids:
                pid = str(pid)
                if pid not in result and pid not in blocked and pid in self._index:
                    result.append(pid)
                    if len(result) >= k:
                        break

        return result[:k]



def get_index() -> Recommender:
    global _INDEX
    if _INDEX is None:
        if not config.RECOMMENDER_INDEX_PATH.exists():
            raise FileNotFoundError(
                "Recommender index not built. Run: Python Scripts/build_recommender.py"
            )
        _INDEX = Recommender.load()

    return _INDEX

def set_index( index: Recommender | None) -> None:
    global _INDEX
    _INDEX = index


def is_loaded() -> bool:
    return _INDEX is not None or config.RECOMMENDER_INDEX_PATH.exists()

def metrics() -> dict:
    if not config.RECOMMENDER_INDEX_PATH.exists():
        return {"status": "not built", "products_indexed": 0}

    index = get_index()

    return{
        "status": "loaded",
        "products_indexed": len(index.product_ids),
        "built_at": index.built_at,
        "model_version": index.model_version
    }
