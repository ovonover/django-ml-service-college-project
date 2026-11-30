# Clothes ML Service

FastAPI microservice for the Thread & Trend capstone. It serves churn
predictions and product recommendations to the Django app through
`web/ml_integration/client.py`.

## Layout

    app/
      main.py              app creation, lifespan, global API-key auth
      config.py            env settings and artifact paths
      auth.py              X-API-Key dependency
      schemas.py           request/response contracts
      api/                 the six endpoints
      services/            catalog_store, recommender, churn_model
    scripts/               deterministic, re-runnable build steps
    data/raw/              products.csv, clickstream_events.csv
    data/processed/        customers.csv (churn training data)
    models/                generated artifacts (gitignored)
    notebooks/             exploration and evaluation
    tests/                 contract and unit tests

## Environment

Create a `.env` in this directory. Use the same values as `web/.env` so the
two services agree:

    MONGODB_URI=mongodb://127.0.0.1:27017/
    MONGODB_DATABASE=clothes_store
    ML_SERVICE_API_KEY=<same value as web/.env>
    MODEL_VERSION=1.0.0

Supported variables:

| Variable | Default | Purpose |
|---|---|---|
| `MONGODB_URI` | `mongodb://localhost:27017/` | MongoDB connection string |
| `MONGODB_DATABASE` | `clothes_store` | Database name |
| `ML_SERVICE_API_KEY` | *(see note)* | Expected `X-API-Key` header value |
| `MODEL_VERSION` | `1.0.0` | Reported by `/health` and `/model-metrics` |

> Note: `app/config.py` currently has a fallback API key hardcoded as a
> default. Remove that default and keep the key only in `.env` before
> committing or deploying; `.env` is gitignored, source code is not.

## Setup

    cd ml-service
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -r requirements-dev.txt

## Build artifacts

    python scripts/generate_data.py        # synthetic CSVs in data/raw and data/processed
    python scripts/train_churn.py          # models/churn_model.joblib + churn_metrics.json
    python scripts/build_recommender.py    # models/recommender_index.joblib

To replace the synthetic data with the real catalog:

    python scripts/export_mongo_data.py    # dump MongoDB products/clickstream to data/raw

Then rebuild both models. `catalog_store` reads MongoDB first and falls back
to the CSVs, so the service and notebooks still work with no database running.

## Run

    uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload

Port **8001** matches Django's `ML_SERVICE_URL` default. Interactive docs:
http://127.0.0.1:8001/docs. Every endpoint requires the `X-API-Key` header
matching `ML_SERVICE_API_KEY`.

## Endpoints

Contract defined by `web/ml_integration/client.py`.

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/health` | — | `{status: "ok", churn_model_loaded, recommender_index_loaded, mongodb, model_version}` |
| POST | `/get-recommendations` | `user_id`, `recent_product_ids`, `preferred_categories`, `exclude_ids`, `k` | `{recommended_product_ids: [...]}` |
| POST | `/similar-products` | `product_id`, `k` | `{similar_product_ids: [...]}` |
| POST | `/predict-churn` | `customers: [...]` | `{predictions: [{user_id, churn_probability, risk_level}]}` |
| GET | `/model-metrics` | — | `{model_version, churn, recommender}` |
| POST | `/reload-recommender` | — | `{status: "reloaded", products_indexed}` |

Examples:

    curl -H "X-API-Key: <key>" http://127.0.0.1:8001/health

    curl -H "X-API-Key: <key>" -H "Content-Type: application/json" \
      -X POST http://127.0.0.1:8001/predict-churn \
      -d '{"customers":[{"user_id":1,"tenure_days":400,"total_orders":12,
           "days_since_last_order":5,"total_spend":840.5,"avg_order_value":70.04,
           "sessions_last_30d":9,"views_last_30d":40,"device_count":2}]}'

    curl -H "X-API-Key: <key>" -H "Content-Type: application/json" \
      -X POST http://127.0.0.1:8001/get-recommendations \
      -d '{"user_id":1,"recent_product_ids":["P0001"],
           "preferred_categories":["Tops"],"exclude_ids":[],"k":8}'

## How it works

**Churn** — features are the eight keys produced by
`web/ml_integration/features.py`. The service reorders them to the exact
training order before inference, so adding or renaming a feature requires
retraining. Risk levels are `HIGH` (>= 0.66), `MEDIUM` (>= 0.33), `LOW`,
matching `analytics.models.ChurnPrediction.RISK_CHOICES`.

**Recommender** — TF-IDF over product name, description, category, tags and
colors, with cosine similarity between products. `/get-recommendations`
combines recency-weighted similarity to recently viewed items, a boost for
preferred categories, and clickstream popularity as a tie-breaker and
fallback. Already-viewed and excluded products are removed from the result.
`POST /reload-recommender` rebuilds the index after catalog edits.

**Catalog access** — `catalog_store` queries MongoDB collections `products`
and `clickstream_events`. If MongoDB is unreachable it reads the CSV exports
in `data/raw`, which keeps tests and notebooks runnable offline.

## Tests

    pytest -q

## Notebooks

`01_churn_data_exploration`, `02_churn_model_training`,
`03_recommender_exploration`, `04_model_evaluation_export`. Run Jupyter from
this directory:

    jupyter lab
Two things worth fixing while you're in there (not part of the README):
1. app/config.py:11 has a real-looking API key hardcoded as the default. Move it to .env only — .env is gitignored, source is tracked.
2. .env.example doesn't exist yet. Create it with the four variables listed in the README so setup is reproducible.