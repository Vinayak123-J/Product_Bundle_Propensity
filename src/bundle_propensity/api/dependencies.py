"""FastAPI dependency providers for shared services and repositories."""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends

from bundle_propensity.api.services.analytics_service import AnalyticsService
from bundle_propensity.api.services.bundle_service import BundleService
from bundle_propensity.api.services.decision_engine_service import DecisionEngineService
from bundle_propensity.api.services.propensity_service import PropensityService
from bundle_propensity.assistant import AssistantService, AssistantToolkit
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


def get_user_repository(store: MongoStore = Depends(get_mongo_store)) -> UserRepository:
    return UserRepository(store)


def get_bundle_repository(store: MongoStore = Depends(get_mongo_store)) -> BundleRepository:
    return BundleRepository(store)


def get_chat_repository(store: MongoStore = Depends(get_mongo_store)) -> ChatHistoryRepository:
    return ChatHistoryRepository(store)


def get_decision_engine_service(
    propensity_service: PropensityService = Depends(get_propensity_service),
    settings: Settings = Depends(get_app_settings),
) -> DecisionEngineService:
    return DecisionEngineService(propensity_service, settings)


def get_bundle_service(
    bundle_repo: BundleRepository = Depends(get_bundle_repository),
    decision_service: DecisionEngineService = Depends(get_decision_engine_service),
) -> BundleService:
    return BundleService(bundle_repo, decision_service)


def get_assistant_service(
    decision_service: DecisionEngineService = Depends(get_decision_engine_service),
    bundle_service: BundleService = Depends(get_bundle_service),
    analytics_service: AnalyticsService = Depends(get_analytics_service),
    chat_repo: ChatHistoryRepository = Depends(get_chat_repository),
    settings: Settings = Depends(get_app_settings),
) -> AssistantService:
    toolkit = AssistantToolkit(
        decision_service=decision_service,
        bundle_service=bundle_service,
        analytics_service=analytics_service,
    )
    return AssistantService(
        toolkit=toolkit,
        chat_repo=chat_repo,
        settings=settings,
    )
