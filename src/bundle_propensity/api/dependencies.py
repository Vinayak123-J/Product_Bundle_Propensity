"""FastAPI dependency providers for shared services and repositories."""

from __future__ import annotations

from functools import lru_cache

from bundle_propensity.api.services.analytics_service import AnalyticsService
from bundle_propensity.api.services.propensity_service import PropensityService
from bundle_propensity.config import Settings, get_settings
from bundle_propensity.db.mongo_store import MongoStore


def get_app_settings() -> Settings:
    return get_settings()


@lru_cache(maxsize=1)
def get_propensity_service() -> PropensityService:
    return PropensityService()


@lru_cache(maxsize=1)
def get_mongo_store() -> MongoStore:
    return MongoStore()


@lru_cache(maxsize=1)
def get_analytics_service() -> AnalyticsService:
    return AnalyticsService()
