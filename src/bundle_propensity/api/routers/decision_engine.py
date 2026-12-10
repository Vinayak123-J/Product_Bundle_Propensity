"""Bundle Decision Engine endpoints: Decide, Explain, Prove (Backtest), Simulate."""

from fastapi import APIRouter, Depends, HTTPException

from bundle_propensity.api.auth import AuthenticatedUser, require_current_user
from bundle_propensity.api.dependencies import get_decision_engine_service
from bundle_propensity.api.schemas.decision_engine import SimulateRequest
from bundle_propensity.api.services.decision_engine_service import DecisionEngineService

router = APIRouter(prefix="/decision-engine", tags=["Decision Engine"])


@router.get("/customers/{customer_id}")
def decide_customer(
    customer_id: int,
    _user: AuthenticatedUser = Depends(require_current_user),
    service: DecisionEngineService = Depends(get_decision_engine_service),
):
    try:
        result = service.decide_for_customer(customer_id)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    if result is None:
        raise HTTPException(status_code=404, detail=f"Customer ID {customer_id} was not found.")
    return result


@router.get("/backtest")
def backtest_proof(
    _user: AuthenticatedUser = Depends(require_current_user),
    service: DecisionEngineService = Depends(get_decision_engine_service),
):
    try:
        return service.get_backtest_report()
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/simulate")
def simulate_profit(
    payload: SimulateRequest,
    _user: AuthenticatedUser = Depends(require_current_user),
    service: DecisionEngineService = Depends(get_decision_engine_service),
):
    try:
        return service.simulate(
            bundle_price=payload.bundle_price,
            discount_pct=payload.discount_pct,
            gross_margin_pct=payload.gross_margin_pct,
            expected_uptake_pct=payload.expected_uptake_pct,
            target_customers=payload.target_customers,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
