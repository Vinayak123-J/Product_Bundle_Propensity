"""Schemas for bundle propensity scoring, health, and prediction logs."""

from typing import Any

from pydantic import BaseModel, Field


class CustomerData(BaseModel):
    total_orders: int = Field(ge=0)
    total_spend: float = Field(ge=0)
    total_quantity: int = Field(ge=0)
    unique_products: int = Field(ge=0)
    avg_order_value: float = Field(ge=0)
    avg_items_per_order: float = Field(ge=0)
    days_since_last_order: int = Field(ge=0)
    purchase_frequency: float = Field(ge=0)


class PredictionResponse(BaseModel):
    propensity_score: float
    percentage: str
    recommendation: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    recommender_ready: bool
    mongodb_connected: bool


class PredictionHistoryResponse(BaseModel):
    count: int
    mongodb_connected: bool
    history: list[dict[str, Any]]
