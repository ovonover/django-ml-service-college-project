from fastapi import APIRouter

from app import config
from app.services import catalog_store, churn_model

from app.schemas import HealthResponse
from app.services import recommender

router = APIRouter(tags=["health"])

@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        churn_model_loaded=churn_model.is_loaded(),
        recommender_index_loaded=recommender.is_loaded(),
        mongodb="ok" if catalog_store.ping() else "unavailable",
        model_version=config.MODEL_VERSION,
    )