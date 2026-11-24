from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    user_id: int
    tenure_days: int = Field(ge=0)
    total_orders: int = Field(ge=0)
    days_since_last_order: int = Field(ge=0)
    total_spend: float = Field(ge=0)
    avg_order_value: float = Field(ge=0)
    sessions_last_30d: int = Field(ge=0)
    views_last_30d: int = Field(ge=0)
    device_count: int = Field(ge=1)


class ChurnPredictionRequest(BaseModel):
    customers: list[CustomerFeatures]


class ChurnPredictionItem(BaseModel):
    user_id: int
    churn_probability: float
    risk_level: str


class ChurnPredictionResponse(BaseModel):
    predictions: list[ChurnPredictionItem]


class RecommendationRequest(BaseModel):
    user_id: int | None = None
    recent_product_ids: list[str] = Field(default_factory=list)
    preferred_categories: list[str] = Field(default_factory=list)
    exclude_ids: list[str] = Field(default_factory=list)
    k: int = Field(default=8, ge=1, le=50)


class RecommendationResponse(BaseModel):
    recommended_product_ids: list[str]


class SimilarProductsRequest(BaseModel):
    product_id: str
    k: int = Field(default=4, ge=1, le=50)


class SimilarProductsResponse(BaseModel):
    similar_product_ids: list[str]


class ReloadResponse(BaseModel):
    status: str
    products_indexed: int


class HealthResponse(BaseModel):
    status: str
    churn_model_loaded: bool
    recommender_index_loaded: bool
    mongodb: str
    model_version: str


class MetricsResponse(BaseModel):
    model_version: str
    churn: dict
    recommender: dict