"""Product catalogue endpoints."""

from io import StringIO

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from bundle_propensity.api.services.recommendation_service import load_catalogue, product_page

router = APIRouter(prefix="/products", tags=["Products"])


@router.get("")
def list_products(
    search: str = "",
    sort_by: str = Query("popularity", pattern="^(popularity|revenue|price|description)$"),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
):
    try:
        return product_page(search, sort_by, page, page_size)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.get("/export.csv")
def export_products_csv():
    try:
        buffer = StringIO()
        load_catalogue().to_csv(buffer, index=False)
        buffer.seek(0)
        return StreamingResponse(
            iter([buffer.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=product_catalogue.csv"},
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
