"""Customer analytics, purchase history, and personalized recommendation endpoints."""

from io import StringIO

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from bundle_propensity.api.services.recommendation_service import (
    customer_analytics,
    customer_history_page,
    customer_ids,
    get_customer_transactions,
    personalized_recommendations,
)

router = APIRouter(prefix="/customers", tags=["Customers"])


@router.get("")
def list_customers(
    search: str = "",
    limit: int = Query(100, ge=1, le=1000),
):
    try:
        matches = customer_ids(search, limit)
        return {"count": len(matches), "customer_ids": matches}
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.get("/{customer_id}")
def get_customer(customer_id: int):
    try:
        summary = customer_analytics(customer_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    if summary is None:
        raise HTTPException(status_code=404, detail="Customer ID was not found.")
    return summary


@router.get("/{customer_id}/history")
def get_customer_history(
    customer_id: int,
    page: int = Query(1, ge=1),
    page_size: int = Query(100, ge=1, le=500),
):
    try:
        history = customer_history_page(customer_id, page, page_size)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    if history is None:
        raise HTTPException(status_code=404, detail="Customer ID was not found.")
    return history


@router.get("/{customer_id}/history.csv")
def export_customer_history_csv(customer_id: int):
    try:
        transactions = get_customer_transactions(customer_id)
        if transactions.empty:
            raise HTTPException(status_code=404, detail="Customer ID was not found.")
        transactions = transactions.rename(
            columns={
                "InvoiceNo": "invoice_number",
                "InvoiceDate": "invoice_date",
                "Description": "product_name",
                "StockCode": "stock_code",
                "Quantity": "quantity",
                "UnitPrice": "unit_price",
                "Revenue": "transaction_value",
            }
        )[
            [
                "invoice_number",
                "invoice_date",
                "product_name",
                "stock_code",
                "quantity",
                "unit_price",
                "transaction_value",
            ]
        ]
        buffer = StringIO()
        transactions.to_csv(buffer, index=False)
        buffer.seek(0)
        return StreamingResponse(
            iter([buffer.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename=customer_{customer_id}_history.csv"
            },
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.get("/{customer_id}/recommendations")
def get_customer_recommendations(
    customer_id: int,
    top_n: int = Query(10, ge=1, le=50),
):
    try:
        result = personalized_recommendations(customer_id, top_n)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    if result is None:
        raise HTTPException(status_code=404, detail="Customer ID was not found.")
    return result
