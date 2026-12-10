"""Bundle Store generation, persistence, workflow, and CSV export endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse

from bundle_propensity.api.auth import (
    AuthenticatedUser,
    require_admin,
    require_current_user,
)
from bundle_propensity.api.dependencies import get_bundle_service
from bundle_propensity.api.schemas.bundle import (
    BundleCreateRequest,
    BundleDetailResponse,
    BundleGenerateRequest,
    BundleListResponse,
    BundleRecordResponse,
    BundleUpdateRequest,
)
from bundle_propensity.api.services.bundle_service import BundleService
from bundle_propensity.db import BundleNotFoundError

router = APIRouter(prefix="/bundles", tags=["Bundles"])


@router.post("/generate")
def generate_bundles(
    payload: BundleGenerateRequest,
    _user: AuthenticatedUser = Depends(require_current_user),
    bundle_service: BundleService = Depends(get_bundle_service),
):
    try:
        return bundle_service.generate_candidates(
            customer_id=payload.customer_id,
            stock_code=payload.stock_code,
            limit=payload.limit,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("", response_model=BundleRecordResponse, status_code=status.HTTP_201_CREATED)
def save_bundle(
    payload: BundleCreateRequest,
    current_user: AuthenticatedUser = Depends(require_current_user),
    bundle_service: BundleService = Depends(get_bundle_service),
):
    return bundle_service.save_bundle(
        name=payload.name,
        product_codes=payload.product_codes,
        description=payload.description,
        discount_pct=payload.discount_pct,
        evidence=payload.evidence,
        actor=current_user.username,
        source_customer_id=payload.source_customer_id,
    )


@router.get("", response_model=BundleListResponse)
def list_bundles(
    bundle_status: str | None = Query(default=None, alias="status"),
    search: str | None = Query(default=None, max_length=100),
    min_discount: float | None = Query(default=None, ge=0.0, le=100.0),
    max_discount: float | None = Query(default=None, ge=0.0, le=100.0),
    limit: int = Query(default=100, ge=1, le=500),
    skip: int = Query(default=0, ge=0),
    _user: AuthenticatedUser = Depends(require_current_user),
    bundle_service: BundleService = Depends(get_bundle_service),
):
    rows = bundle_service.list_bundles(
        status=bundle_status,
        search=search,
        min_discount=min_discount,
        max_discount=max_discount,
        limit=limit,
        skip=skip,
    )
    return BundleListResponse(count=len(rows), bundles=rows)


@router.get("/export.csv")
def export_bundles_csv(
    bundle_status: str | None = Query(default=None, alias="status"),
    search: str | None = Query(default=None, max_length=100),
    _user: AuthenticatedUser = Depends(require_current_user),
    bundle_service: BundleService = Depends(get_bundle_service),
):
    csv_text = bundle_service.export_csv(status=bundle_status, search=search)
    return StreamingResponse(
        iter([csv_text]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=bundles_export.csv"},
    )


@router.get("/{bundle_id}", response_model=BundleDetailResponse)
def get_bundle_detail(
    bundle_id: str,
    _user: AuthenticatedUser = Depends(require_current_user),
    bundle_service: BundleService = Depends(get_bundle_service),
):
    bundle = bundle_service.bundle_repo.get_bundle(bundle_id)
    if bundle is None:
        raise BundleNotFoundError(f"Bundle '{bundle_id}' was not found.")
    events = bundle_service.bundle_repo.get_events(bundle_id=bundle_id, limit=50)
    return BundleDetailResponse(bundle=bundle, events=events)


@router.patch("/{bundle_id}", response_model=BundleRecordResponse)
def edit_bundle(
    bundle_id: str,
    payload: BundleUpdateRequest,
    admin_user: AuthenticatedUser = Depends(require_admin),
    bundle_service: BundleService = Depends(get_bundle_service),
):
    return bundle_service.update_bundle(
        bundle_id,
        actor=admin_user.username,
        name=payload.name,
        description=payload.description,
        discount_pct=payload.discount_pct,
        product_codes=payload.product_codes,
    )


@router.post("/{bundle_id}/approve", response_model=BundleRecordResponse)
def approve_bundle(
    bundle_id: str,
    admin_user: AuthenticatedUser = Depends(require_admin),
    bundle_service: BundleService = Depends(get_bundle_service),
):
    return bundle_service.bundle_repo.set_status(
        bundle_id, new_status="approved", actor=admin_user.username
    )


@router.post("/{bundle_id}/archive", response_model=BundleRecordResponse)
def archive_bundle(
    bundle_id: str,
    admin_user: AuthenticatedUser = Depends(require_admin),
    bundle_service: BundleService = Depends(get_bundle_service),
):
    return bundle_service.bundle_repo.set_status(
        bundle_id, new_status="archived", actor=admin_user.username
    )
