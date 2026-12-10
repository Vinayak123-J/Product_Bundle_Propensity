"""Health and service metadata endpoints."""

from fastapi import APIRouter, Depends

from bundle_propensity.api.dependencies import get_mongo_store, get_propensity_service
from bundle_propensity.api.schemas.prediction import HealthResponse
from bundle_propensity.api.services.propensity_service import PropensityService
from bundle_propensity.api.services.recommendation_service import is_recommender_ready
from bundle_propensity.db.mongo_store import MongoStore

router = APIRouter(tags=["Health"])


@router.get("/")
def home() -> dict[str, str]:
    return {
        "message": "Product Bundle Propensity API is running",
        "docs": "/docs",
    }


@router.get("/health", response_model=HealthResponse)
def health(
    propensity_service: PropensityService = Depends(get_propensity_service),
    mongo_store: MongoStore = Depends(get_mongo_store),
) -> HealthResponse:
    return HealthResponse(
        status="healthy",
        model_loaded=propensity_service.is_loaded,
        recommender_ready=is_recommender_ready(),
        mongodb_connected=mongo_store.is_connected,
    )
