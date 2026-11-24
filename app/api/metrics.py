from fastapi import APIRouter

from app.services import churn_model
from app import config
from app.schemas import MetricsResponse
from app.services import recommender

router = APIRouter(tags=["metrics"])

@router.get("/model-metrics", response_model=MetricsResponse)
def model_metrics() -> MetricsResponse:
    return MetricsResponse(
        model_version=config.MODEL_VERSION,
        churn=churn_model.metrics(),
        recommender=recommender.metrics(),
    )