"""Bundle propensity prediction and history endpoints."""

from io import StringIO

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from backend.dependencies import get_mongo_store, get_propensity_service
from backend.repositories.mongo_store import MongoStore
from backend.schemas.prediction import (
    CustomerData,
    PredictionHistoryResponse,
    PredictionResponse,
)
from backend.services.propensity_service import PropensityService

router = APIRouter(tags=["Propensity"])


@router.post("/predict", response_model=PredictionResponse)
def predict_bundle(
    data: CustomerData,
    propensity_service: PropensityService = Depends(get_propensity_service),
    mongo_store: MongoStore = Depends(get_mongo_store),
):
    try:
        payload = data.model_dump()
        result = propensity_service.score_customer(payload)
        mongo_store.log_prediction(payload, result)
        return result
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/history", response_model=PredictionHistoryResponse)
def prediction_history(
    limit: int = 100,
    mongo_store: MongoStore = Depends(get_mongo_store),
) -> PredictionHistoryResponse:
    records = mongo_store.get_history(limit=min(limit, 1000))
    return PredictionHistoryResponse(
        count=len(records),
        mongodb_connected=mongo_store.is_connected,
        history=records,
    )


@router.get("/history.csv")
def prediction_history_csv(
    limit: int = 100,
    mongo_store: MongoStore = Depends(get_mongo_store),
):
    records = mongo_store.get_history(limit=min(limit, 1000))
    buffer = StringIO()
    if records:
        pd.DataFrame(records).to_csv(buffer, index=False)
    else:
        buffer.write("message\nNo prediction history available\n")
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=prediction_history.csv"},
    )
