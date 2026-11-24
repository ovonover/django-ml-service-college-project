from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI

from app import config
from app.services import churn_model
from app.api import churn, health, metrics, recommendations
from app.auth import required_api_key
from app.services import recommender

@asynccontextmanager
async def lifespan(app: FastAPI):
    try: 
        if config.CHURN_MODEL_PATH.exists():
            churn_model.load_model()

    except Exception:
        pass


    try:
        if config.RECOMMENDER_INDEX_PATH.exists():
            recommender.get_index()
    except Exception:
        pass
    yield


app = FastAPI(
    title="Clothes ML Service",
    version=config.MODEL_VERSION,
    lifespan=lifespan,
    dependencies=[Depends(required_api_key)],
)


app.include_router(health.router)
app.include_router(recommendations.router)
app.include_router(churn.router)
app.include_router(metrics.router)