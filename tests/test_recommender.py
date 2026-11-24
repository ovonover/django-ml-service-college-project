from app.services.recommender import Recommender

PRODUCTS = [
    {"id": "P0001", "name": "Cotton T-Shirt", "description": "soft cotton tee",
     "category": "Tops", "tags": ["cotton"], "colors": ["Blue"]},
    {"id": "P0002", "name": "Denim Jacket", "description": "blue denim jacket",
     "category": "Outerwear", "tags": ["denim"], "colors": ["Blue"]},
    {"id": "P0003", "name": "Linen Shirt", "description": "light linen shirt",
     "category": "Tops", "tags": ["linen"], "colors": ["White"]},
    {"id": "P0004", "name": "Wool Sweater", "description": "warm wool sweater",
     "category": "Tops", "tags": ["wool"], "colors": ["Grey"]},
]


def test_similar_excludes_self():
    index = Recommender.build(PRODUCTS, "test")
    ids = index.similar_product_ids("P0001", 2)
    assert "P0001" not in ids
    assert len(ids) <= 2


def test_unknown_product_returns_empty():
    index = Recommender.build(PRODUCTS, "test")
    assert index.similar_product_ids("DOES-NOT-EXIST", 4) == []


def test_recommend_respects_exclusions():
    index = Recommender.build(PRODUCTS, "test")
    ids = index.recommend(
        recent_id=["P0001"],
        preferred_categories=["Tops"],
        exclude_ids=["P0002"],
        popularity_ids=["P0003"],
        k=2,
    )
    assert len(ids) == 2
    assert "P0001" not in ids and "P0002" not in ids