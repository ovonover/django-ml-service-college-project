from fastapi import APIRouter, HTTPException

from app.services import catalog_store
from app import config
from app.schemas import (
    RecommendationRequest,
    RecommendationResponse,
    ReloadResponse,
    SimilarProductsRequest,
    SimilarProductsResponse,
)

from app.services import recommender
from app.services.recommender import Recommender

router = APIRouter(tags=["recommendations"])



def _index() -> Recommender:
    try: 
        return recommender.get_index()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/get-recommendations", response_model=RecommendationResponse)
def get_recommendations(request: RecommendationRequest) -> RecommendationResponse:
    index = _index()

    popular = catalog_store.popularity(
        exclude_ids=request.exclude_ids, limit=max(request.k * 3, 20)
    )

    ids = index.recommend(
        recent_id=request.recent_product_ids,
        preferred_categories=request.preferred_categories,
        exclude_ids=request.exclude_ids,
        popularity_ids=popular,
        k=request.k,
    )

    return RecommendationResponse(recommended_product_ids=ids)


@router.post("/similar-products", response_model=SimilarProductsResponse)
def similar_products(request: SimilarProductsRequest) -> SimilarProductsResponse:
    ids = _index().similar_product_ids(request.product_id, request.k)

    return SimilarProductsResponse(similar_product_ids=ids)


@router.post("/reload-recommender", response_model=ReloadResponse)
def reload_recommender() -> ReloadResponse:
    # Rebuild the TF-IDF index after the catalog edits (admin action)

    catalog_store.clear_cache()

    products = catalog_store.get_products()

    index = Recommender.build(products, config.MODEL_VERSION)
    index.save()

    recommender.set_index(index)

    return ReloadResponse(status="reloaded", products_indexed=len(index.product_ids))