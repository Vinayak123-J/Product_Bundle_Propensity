"""Service wrapper for the Bundle Decision Engine and zero-leakage backtest report."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from bundle_propensity.api.services.propensity_service import PropensityService
from bundle_propensity.api.services.recommendation_service import (
    load_association_rules,
    load_catalogue,
    load_recommendation_artifact,
    load_transactions,
)
from bundle_propensity.config import Settings, get_settings
from bundle_propensity.pipeline.decision_engine import (
    decide_customer_bundle,
    simulate_bundle_profit,
)


class DecisionEngineService:
    """Orchestrates live customer bundle decisions, backtest proof, and profit simulations."""

    def __init__(
        self,
        propensity_service: PropensityService,
        settings: Settings | None = None,
    ):
        self.propensity_service = propensity_service
        self.settings = settings or get_settings()

    def decide_for_customer(self, customer_id: int) -> dict[str, Any] | None:
        self.propensity_service.ensure_loaded()
        transactions = load_transactions()
        catalogue = load_catalogue()
        rules = load_association_rules()
        artifact = load_recommendation_artifact()
        as_of = transactions["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

        return decide_customer_bundle(
            customer_id=customer_id,
            history=transactions,
            catalogue_df=catalogue,
            rules_df=rules,
            propensity_model=self.propensity_service.model,
            recommender_artifact=artifact,
            as_of=as_of,
        )

    def get_backtest_report(self) -> dict[str, Any]:
        path = self.settings.decision_engine_backtest_path
        if not path.exists():
            raise FileNotFoundError(
                f"Decision Engine backtest report is missing: {path}. "
                "Run `python -m bundle_propensity.pipeline.run_all --steps backtest_decision_engine`."
            )
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def simulate(
        *,
        bundle_price: float,
        discount_pct: float,
        gross_margin_pct: float,
        expected_uptake_pct: float,
        target_customers: int = 1,
    ) -> dict[str, Any]:
        return simulate_bundle_profit(
            bundle_price=bundle_price,
            discount_pct=discount_pct,
            gross_margin_pct=gross_margin_pct,
            expected_uptake_pct=expected_uptake_pct,
            target_customers=target_customers,
        )
