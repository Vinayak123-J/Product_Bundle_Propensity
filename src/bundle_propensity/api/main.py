"""FastAPI application entrypoint for the Product Bundle Propensity service."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from bundle_propensity.api.dependencies import get_mongo_store, get_propensity_service
from bundle_propensity.api.routers import analytics, customers, health, predictions, products
from bundle_propensity.config import get_settings


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize shared service singletons on startup."""
    get_propensity_service()
    get_mongo_store()
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    application = FastAPI(
        title="Product Bundle Propensity API",
        description=(
            "Predicts customer bundle propensity, exposes EDA/evaluation analytics, "
            "and serves personalized 30-day product recommendations."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health.router)
    application.include_router(predictions.router)
    application.include_router(products.router)
    application.include_router(customers.router)
    application.include_router(analytics.router)
    return application


app = create_app()

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
