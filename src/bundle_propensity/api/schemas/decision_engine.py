"""Schemas for Bundle Decision Engine simulation."""

from pydantic import BaseModel, Field


class SimulateRequest(BaseModel):
    bundle_price: float = Field(gt=0)
    discount_pct: float = Field(ge=0.0, le=100.0)
    gross_margin_pct: float = Field(ge=0.0, le=100.0)
    expected_uptake_pct: float = Field(ge=0.0, le=100.0)
    target_customers: int = Field(default=1, ge=1, le=1_000_000)
