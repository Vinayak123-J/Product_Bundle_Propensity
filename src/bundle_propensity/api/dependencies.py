"""FastAPI dependency providers for shared services and repositories."""

from __future__ import annotations

from functools import lru_cache

from bundle_propensity.api.services.analytics_service import AnalyticsService
from bundle_propensity.api.services.bundle_service import BundleService
from bundle_propensity.api.services.decision_engine_service import DecisionEngineService
from bundle_propensity.api.services.propensity_service import PropensityService
from bundle_propensity.config import Settings, get_settings
from bundle_propensity.db import (
    BundleRepository,
    ChatHistoryRepository,
    MongoStore,
    UserRepository,
)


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


def get_user_repository() -> UserRepository:
    return UserRepository(get_mongo_store())


def get_bundle_repository() -> BundleRepository:
    return BundleRepository(get_mongo_store())


def get_chat_repository() -> ChatHistoryRepository:
    return ChatHistoryRepository(get_mongo_store())


def get_decision_engine_service() -> DecisionEngineService:
    return DecisionEngineService(get_propensity_service(), get_app_settings())


def get_bundle_service() -> BundleService:
    return BundleService(get_bundle_repository(), get_decision_engine_service())
