"""Analytics, model reports, and dataset export endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from bundle_propensity.api.dependencies import get_analytics_service
from bundle_propensity.api.services.analytics_service import AnalyticsService

router = APIRouter(tags=["Analytics"])


@router.get("/metrics")
def metrics(analytics: AnalyticsService = Depends(get_analytics_service)):
    try:
        return analytics.get_metrics()
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/rules")
def rules(
    limit: int = Query(20, ge=0, le=5000),
    analytics: AnalyticsService = Depends(get_analytics_service),
):
    try:
        return analytics.get_rules(limit=limit)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/test-predictions.csv")
def test_predictions_csv(analytics: AnalyticsService = Depends(get_analytics_service)):
    path = analytics.settings.test_predictions_path
    if not path.exists():
        raise HTTPException(status_code=404, detail="Train the model first.")
    return StreamingResponse(
        path.open("rb"),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=test_predictions.csv"},
    )


@router.get("/analytics/overview")
def analytics_overview(analytics: AnalyticsService = Depends(get_analytics_service)):
    return analytics.get_overview()


@router.get("/analytics/eda")
def analytics_eda(analytics: AnalyticsService = Depends(get_analytics_service)):
    return analytics.get_eda_report()


@router.get("/analytics/features")
def analytics_features(
    sample_limit: int = Query(100, ge=10, le=500),
    analytics: AnalyticsService = Depends(get_analytics_service),
):
    return analytics.get_customer_features_payload(sample_limit=sample_limit)


@router.get("/analytics/pca")
def analytics_pca(analytics: AnalyticsService = Depends(get_analytics_service)):
    return analytics.get_scaling_and_pca()


@router.get("/analytics/feature-importance")
def analytics_feature_importance(analytics: AnalyticsService = Depends(get_analytics_service)):
    return analytics.get_feature_selection_and_importance()


@router.get("/analytics/model-comparison")
def analytics_model_comparison(analytics: AnalyticsService = Depends(get_analytics_service)):
    return analytics.get_model_comparison()


@router.get("/analytics/evaluation")
def analytics_evaluation(analytics: AnalyticsService = Depends(get_analytics_service)):
    return analytics.get_evaluation_details()


@router.get("/analytics/customer-data.csv")
def customer_data_csv(analytics: AnalyticsService = Depends(get_analytics_service)):
    path = analytics.settings.customer_features_path
    if not path.exists():
        raise HTTPException(status_code=404, detail="Customer dataset has not been generated yet.")
    return StreamingResponse(
        path.open("rb"),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=customer_data.csv"},
    )


@router.get("/analytics/rules.csv")
def rules_csv(analytics: AnalyticsService = Depends(get_analytics_service)):
    path = analytics.settings.association_rules_path
    if not path.exists():
        raise HTTPException(
            status_code=404, detail="Association rules have not been generated yet."
        )
    return StreamingResponse(
        path.open("rb"),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=association_rules.csv"},
    )
