import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "clothes_store")
API_KEY = os.getenv("ML_SERVICE_API_KEY", "0B95Fhi0ma_GbX2Iv2siM5Y4r8gQWt3FZyO9jbWFEiA")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")

MODELS_DIR = ROOT / "models"
DATA_RAW_DIR = ROOT / "data" / "raw"
DATA_PROCESSED_DIR = ROOT / "data" / "processed"

CHURN_MODEL_PATH = MODELS_DIR / "churn_model.joblib"
CHURN_METRICS_PATH = MODELS_DIR / "churn_metrics.json"
RECOMMENDER_INDEX_PATH = MODELS_DIR / "recommender_index.joblib"

for _directory in (MODELS_DIR, DATA_RAW_DIR, DATA_PROCESSED_DIR):
    _directory.mkdir(parents=True, exist_ok=True)