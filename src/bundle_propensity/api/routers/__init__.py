"""API router exports."""

from bundle_propensity.api.routers import (
    analytics,
    auth,
    bundles,
    customers,
    decision_engine,
    health,
    predictions,
    products,
)

__all__ = [
    "analytics",
    "auth",
    "bundles",
    "customers",
    "decision_engine",
    "health",
    "predictions",
    "products",
]
