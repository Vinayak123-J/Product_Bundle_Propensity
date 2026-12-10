"""Read-only backend tools (plus confirmed draft save) used by the AI Assistant."""

from __future__ import annotations

from typing import Any

from bundle_propensity.api.services.analytics_service import AnalyticsService
from bundle_propensity.api.services.bundle_service import BundleService
from bundle_propensity.api.services.decision_engine_service import DecisionEngineService
from bundle_propensity.api.services.recommendation_service import (
    customer_analytics,
    load_catalogue,
)
from bundle_propensity.db import DatabaseUnavailableError, DuplicateBundleError, ValidationError


class AssistantToolkit:
    """Exposes strictly grounded backend lookups to the AI Assistant."""

    def __init__(
        self,
        *,
        decision_service: DecisionEngineService,
        bundle_service: BundleService,
        analytics_service: AnalyticsService,
    ):
        self.decision_service = decision_service
        self.bundle_service = bundle_service
        self.analytics_service = analytics_service

    def recommend_for_customer(self, customer_id: int) -> dict[str, Any]:
        try:
            decision = self.decision_service.decide_for_customer(customer_id)
            if decision is None:
                return {
                    "tool": "recommend_for_customer",
                    "available": False,
                    "customer_id": customer_id,
                    "missing_reason": f"Customer {customer_id} was not found in cleaned transaction history.",
                }
            summary = customer_analytics(customer_id) or {}
            return {
                "tool": "recommend_for_customer",
                "available": True,
                "customer_id": customer_id,
                "decision": decision["decision"],
                "decision_reason": decision["decision_reason"],
                "bundle": decision["bundle"],
                "evidence": decision["evidence"],
                "top_products": summary.get("top_products", [])[:5],
            }
        except FileNotFoundError as exc:
            return {
                "tool": "recommend_for_customer",
                "available": False,
                "customer_id": customer_id,
                "missing_reason": str(exc),
            }

    def list_saved_bundles(
        self,
        *,
        status: str | None = "approved",
        search: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        try:
            rows = self.bundle_service.list_bundles(status=status, search=search, limit=limit)
            return {
                "tool": "list_saved_bundles",
                "available": True,
                "status_filter": status or "all",
                "search": search,
                "count": len(rows),
                "bundles": rows,
            }
        except DatabaseUnavailableError as exc:
            return {
                "tool": "list_saved_bundles",
                "available": False,
                "missing_reason": str(exc),
                "bundles": [],
            }

    def find_bundle_details(self, query: str) -> dict[str, Any]:
        try:
            direct = self.bundle_service.bundle_repo.get_bundle(query)
            if direct is not None:
                return {"tool": "find_bundle_details", "available": True, "bundles": [direct]}
            matches = self.bundle_service.list_bundles(status=None, search=query, limit=5)
            return {
                "tool": "find_bundle_details",
                "available": True,
                "bundles": matches,
            }
        except DatabaseUnavailableError as exc:
            return {
                "tool": "find_bundle_details",
                "available": False,
                "missing_reason": str(exc),
                "bundles": [],
            }

    def get_co_purchased_products(
        self,
        *,
        stock_code: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        try:
            candidates = self.bundle_service.generate_candidates(stock_code=stock_code, limit=limit)
            if candidates.get("suggestions"):
                return {
                    "tool": "get_co_purchased_products",
                    "available": True,
                    "stock_code": stock_code,
                    "suggestions": candidates["suggestions"],
                }
            # Fallback to raw top rules with catalogue descriptions
            rules_res = self.analytics_service.get_rules(limit=limit)
            cat = load_catalogue().set_index("StockCode")["Description"].to_dict()
            enriched = []
            for r in rules_res.get("rules", []):
                ant = [c.strip() for c in str(r.get("antecedents", "")).split(",") if c.strip()]
                con = [c.strip() for c in str(r.get("consequents", "")).split(",") if c.strip()]
                enriched.append(
                    {
                        "antecedents": ant,
                        "antecedent_names": [str(cat.get(c, c)) for c in ant],
                        "consequents": con,
                        "consequent_names": [str(cat.get(c, c)) for c in con],
                        "support": r.get("support"),
                        "confidence": r.get("confidence"),
                        "lift": r.get("lift"),
                    }
                )
            return {
                "tool": "get_co_purchased_products",
                "available": bool(enriched),
                "stock_code": stock_code,
                "rules": enriched,
                "missing_reason": None if enriched else "No association rules matched.",
            }
        except FileNotFoundError as exc:
            return {
                "tool": "get_co_purchased_products",
                "available": False,
                "missing_reason": str(exc),
            }

    def get_model_quality(self) -> dict[str, Any]:
        metrics = {}
        comparison = {}
        backtest = {}
        missing: list[str] = []

        try:
            metrics = self.analytics_service.get_metrics()
        except FileNotFoundError:
            missing.append("propensity model metrics")
        comparison = self.analytics_service.get_model_comparison()
        eval_details = self.analytics_service.get_evaluation_details()
        rec_metrics = eval_details.get("recommender_metrics", {})
        try:
            backtest = self.decision_service.get_backtest_report()
        except FileNotFoundError:
            missing.append("Decision Engine backtest report")

        return {
            "tool": "get_model_quality",
            "available": bool(metrics or backtest or rec_metrics),
            "propensity_metrics": metrics,
            "model_comparison": comparison,
            "recommender_metrics": rec_metrics,
            "backtest": backtest,
            "missing_items": missing,
        }

    def prepare_draft_from_customer_or_rule(
        self,
        *,
        customer_id: int | None = None,
        stock_code: str | None = None,
        discount_pct: float = 10.0,
    ) -> dict[str, Any]:
        generated = self.bundle_service.generate_candidates(
            customer_id=customer_id, stock_code=stock_code, limit=1
        )
        suggestions = generated.get("suggestions", [])
        if not suggestions:
            return {
                "available": False,
                "message": generated.get("message", "No eligible bundle found to draft."),
            }
        top = suggestions[0]
        return {
            "available": True,
            "requires_confirmation": True,
            "draft_payload": {
                "name": top["name"],
                "product_codes": top["product_codes"],
                "product_names": top["product_names"],
                "bundle_price": top["bundle_price"],
                "discount_pct": round(float(discount_pct), 2),
                "description": top["description"],
                "evidence": top["evidence"],
                "source_customer_id": top["evidence"].get("source_customer_id"),
            },
        }

    def save_confirmed_draft(
        self,
        *,
        draft_payload: dict[str, Any],
        actor: str,
    ) -> dict[str, Any]:
        try:
            saved = self.bundle_service.save_bundle(
                name=draft_payload["name"],
                product_codes=draft_payload["product_codes"],
                description=draft_payload["description"],
                discount_pct=float(draft_payload.get("discount_pct", 0.0)),
                evidence=draft_payload.get("evidence", {}),
                actor=actor,
                source_customer_id=draft_payload.get("source_customer_id"),
            )
            return {"saved": True, "bundle": saved}
        except (DuplicateBundleError, ValidationError, DatabaseUnavailableError) as exc:
            return {"saved": False, "error": str(exc)}
