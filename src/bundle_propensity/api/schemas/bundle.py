"""Bundle Store request and response schemas."""

from typing import Any

from pydantic import BaseModel, Field


class BundleGenerateRequest(BaseModel):
    customer_id: int | None = Field(default=None, ge=1)
    stock_code: str | None = Field(default=None, max_length=32)
    limit: int = Field(default=5, ge=1, le=20)


class BundleCreateRequest(BaseModel):
    name: str = Field(min_length=3, max_length=120)
    product_codes: list[str] = Field(min_length=2, max_length=10)
    description: str = Field(min_length=3, max_length=1000)
    discount_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    evidence: dict[str, Any] = Field(default_factory=dict)
    source_customer_id: int | None = Field(default=None, ge=1)


class BundleUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=3, max_length=120)
    description: str | None = Field(default=None, min_length=3, max_length=1000)
    discount_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    product_codes: list[str] | None = Field(default=None, min_length=2, max_length=10)


class BundleRecordResponse(BaseModel):
    bundle_id: str
    name: str
    product_codes: list[str]
    product_names: list[str]
    description: str
    evidence: dict[str, Any]
    discount_pct: float
    bundle_price: float
    discounted_price: float
    status: str
    bundle_signature: str
    created_by: str
    created_at: str
    updated_at: str


class BundleDetailResponse(BaseModel):
    bundle: BundleRecordResponse
    events: list[dict[str, Any]]


class BundleListResponse(BaseModel):
    count: int
    bundles: list[BundleRecordResponse]
