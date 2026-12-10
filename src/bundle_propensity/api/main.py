"""FastAPI application entrypoint for the Product Bundle Propensity service."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from bundle_propensity.api.auth import bootstrap_users_from_settings
from bundle_propensity.api.dependencies import (
    get_app_settings,
    get_mongo_store,
    get_propensity_service,
    get_user_repository,
)
from bundle_propensity.api.routers import (
    analytics,
    assistant,
    auth,
    bundles,
    customers,
    decision_engine,
    health,
    predictions,
    products,
)
from bundle_propensity.config import get_settings
from bundle_propensity.db import (
    BundleNotFoundError,
    DatabaseUnavailableError,
    DuplicateBundleError,
    DuplicateUserError,
    UserNotFoundError,
    UserRepository,
    ValidationError,
)

logger = logging.getLogger("bundle_propensity.api")


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize shared service singletons and optional bootstrap users on startup."""
    _configure_logging()
    get_propensity_service()
    store = get_mongo_store()
    bootstrap_users_from_settings(UserRepository(store), get_app_settings())
    logger.info("API startup complete (mongodb_connected=%s)", store.is_connected)
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    _configure_logging()
    application = FastAPI(
        title="Product Bundle Propensity API",
        description=(
            "Predicts customer bundle propensity, exposes EDA/evaluation analytics, "
            "serves personalized recommendations, manages the Bundle Store, and runs "
            "the Bundle Decision Engine."
        ),
        version="1.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "%s %s -> %d (%.1fms)",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response

    @application.exception_handler(DatabaseUnavailableError)
    async def db_unavailable_handler(_request: Request, exc: DatabaseUnavailableError):
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc)},
        )

    @application.exception_handler(DuplicateBundleError)
    async def duplicate_bundle_handler(_request: Request, exc: DuplicateBundleError):
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": str(exc)},
        )

    @application.exception_handler(DuplicateUserError)
    async def duplicate_user_handler(_request: Request, exc: DuplicateUserError):
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": str(exc)},
        )

    @application.exception_handler(BundleNotFoundError)
    async def bundle_not_found_handler(_request: Request, exc: BundleNotFoundError):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc)},
        )

    @application.exception_handler(UserNotFoundError)
    async def user_not_found_handler(_request: Request, exc: UserNotFoundError):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc)},
        )

    @application.exception_handler(ValidationError)
    async def domain_validation_handler(_request: Request, exc: ValidationError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": str(exc)},
        )

    application.include_router(health.router)
    application.include_router(auth.router)
    application.include_router(bundles.router)
    application.include_router(decision_engine.router)
    application.include_router(assistant.router)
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
