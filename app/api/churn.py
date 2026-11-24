from fastapi import APIRouter, HTTPException

from app.services import churn_model
from app.schemas import ChurnPredictionRequest, ChurnPredictionResponse

router = APIRouter(tags=["churn"])


@router.post("/predict-churn", response_model=ChurnPredictionResponse)
def predict_churn(request: ChurnPredictionRequest) -> ChurnPredictionResponse:
    if not request.customers:
        return ChurnPredictionResponse(predictions=[])

    try:
        predictions = churn_model.predict([c.model_dump() for c in request.customers])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ChurnPredictionResponse(predictions=predictions)