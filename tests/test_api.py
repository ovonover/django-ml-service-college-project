import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from app import config
from app.services import catalog_store, churn_model
from app.main import app
from app.services import recommender
from app.services.churn_model import FEATURES
from app.services.recommender import Recommender

PRODUCTS = [
    {"id": "P0001", "name": "Cotton T-Shirt", "description": "soft cotton tee",
     "category": "Tops", "tags": ["cotton"], "colors": ["Blue"]},
    {"id": "P0002", "name": "Denim Jacket", "description": "blue denim jacket",
     "category": "Outerwear", "tags": ["denim"], "colors": ["Blue"]},
    {"id": "P0003", "name": "Linen Shirt", "description": "light linen shirt",
     "category": "Tops", "tags": ["linen"], "colors": ["White"]},
]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "")
    monkeypatch.setattr(catalog_store, "ping", lambda: False)
    recommender.set_index(Recommender.build(PRODUCTS, "test"))
    yield TestClient(app)
    recommender.set_index(None)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_get_recommendations(client):
    response = client.post("/get-recommendations", json={
        "user_id": 1,
        "recent_product_ids": ["P0001"],
        "preferred_categories": ["Tops"],
        "exclude_ids": [],
        "k": 2,
    })
    assert response.status_code == 200
    ids = response.json()["recommended_product_ids"]
    assert len(ids) == 2 and "P0001" not in ids


def test_similar_products(client):
    response = client.post("/similar-products", json={"product_id": "P0001", "k": 2})
    assert response.status_code == 200
    assert "P0001" not in response.json()["similar_product_ids"]


def test_auth_is_enforced(monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "secret")
    unauth = TestClient(app).get("/health")
    assert unauth.status_code == 401
    auth = TestClient(app).get("/health", headers={"X-API-Key": "secret"})
    assert auth.status_code == 200


def test_predict_churn(client, monkeypatch, tmp_path):
    X = np.array([[i, i, i, i, i, i, i, i] for i in range(20)], dtype=float)
    y = np.array([i % 2 for i in range(20)])
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    path = tmp_path / "churn.joblib"
    joblib.dump({"model": model, "features": FEATURES, "version": "test"}, path)

    monkeypatch.setattr(config, "CHURN_MODEL_PATH", path)
    churn_model.load_model.cache_clear()

    row = {
        "user_id": 7, "tenure_days": 100, "total_orders": 5,
        "days_since_last_order": 10, "total_spend": 250.0,
        "avg_order_value": 50.0, "sessions_last_30d": 4,
        "views_last_30d": 20, "device_count": 2,
    }
    response = client.post("/predict-churn", json={"customers": [row]})
    assert response.status_code == 200
    prediction = response.json()["predictions"][0]
    assert prediction["user_id"] == 7
    assert prediction["risk_level"] in {"HIGH", "MEDIUM", "LOW"}
    churn_model.load_model.cache_clear()