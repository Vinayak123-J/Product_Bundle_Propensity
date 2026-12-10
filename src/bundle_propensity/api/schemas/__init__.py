"""Pydantic request and response schemas for the API."""

from bundle_propensity.api.schemas.assistant import (
    AssistantChatRequest,
    AssistantChatResponse,
)
from bundle_propensity.api.schemas.auth import (
    LoginRequest,
    LoginResponse,
    UserCreateRequest,
    UserResponse,
)
from bundle_propensity.api.schemas.bundle import (
    BundleCreateRequest,
    BundleDetailResponse,
    BundleGenerateRequest,
    BundleListResponse,
    BundleRecordResponse,
    BundleUpdateRequest,
)
from bundle_propensity.api.schemas.decision_engine import SimulateRequest
from bundle_propensity.api.schemas.prediction import (
    CustomerData,
    HealthResponse,
    PredictionHistoryResponse,
    PredictionResponse,
)

__all__ = [
    "AssistantChatRequest",
    "AssistantChatResponse",
    "BundleCreateRequest",
    "BundleDetailResponse",
    "BundleGenerateRequest",
    "BundleListResponse",
    "BundleRecordResponse",
    "BundleUpdateRequest",
    "CustomerData",
    "HealthResponse",
    "LoginRequest",
    "LoginResponse",
    "PredictionHistoryResponse",
    "PredictionResponse",
    "SimulateRequest",
    "UserCreateRequest",
    "UserResponse",
]
