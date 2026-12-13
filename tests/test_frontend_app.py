import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from bundle_propensity.dashboard import api_client

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_ENTRY = PROJECT_ROOT / "src" / "bundle_propensity" / "dashboard" / "streamlit_app.py"

MOCK_OVERVIEW = {
    "customer_records": 5294,
    "bundle_target_rate": 0.4233,
    "bundle_counts": {"No Bundle": 3053, "Bundle": 2241},
    "feature_defaults": {
        "total_orders": 8.0,
        "total_spend": 2500.0,
        "total_quantity": 100.0,
        "unique_products": 30.0,
        "avg_order_value": 300.0,
        "avg_items_per_order": 15.0,
        "days_since_last_order": 30.0,
        "purchase_frequency": 0.2,
    },
    "metrics": {"best_model": "Random Forest", "roc_auc": 0.7138},
}

MOCK_BUNDLE = {
    "bundle_id": "abc123def456",
    "name": "Regency Teacup Trio",
    "product_codes": ["22698", "22697", "22699"],
    "product_names": ["PINK REGENCY TEACUP", "GREEN REGENCY TEACUP", "ROSES REGENCY TEACUP"],
    "description": "Co-purchased porcelain teacup trio.",
    "evidence": {"support": 0.0205, "confidence": 0.7115, "lift": 24.65, "model_score": 0.81},
    "discount_pct": 10.0,
    "bundle_price": 8.85,
    "discounted_price": 7.97,
    "status": "approved",
    "bundle_signature": "22697|22698|22699",
    "created_by": "test_admin",
    "created_at": "2026-12-11T00:00:00+00:00",
    "updated_at": "2026-12-11T00:00:00+00:00",
}

MOCK_BACKTEST = {
    "backtest_window": {
        "backtest_start": "2011-11-09",
        "backtest_end": "2011-12-09",
        "evaluated_active_customers": 3259,
        "customers_with_future_purchase": 1279,
        "pre_cutoff_rules_count": 86,
    },
    "leakage_guarantee": "Strict pre-cutoff evaluation.",
    "strategies": [
        {
            "strategy": "Decision Engine",
            "customers_evaluated": 3259,
            "offers_made": 682,
            "coverage": 0.2093,
            "hit_rate": 0.0608,
            "precision": 0.2903,
            "multi_item_precision": 0.1642,
        }
    ],
}


class TestStreamlitApp(unittest.TestCase):
    def test_login_flow_and_bundle_store(self):
        with (
            patch.object(
                api_client,
                "login_user",
                return_value={
                    "access_token": "tok-123",
                    "token_type": "bearer",
                    "expires_in": 28800,
                    "user": {"username": "viewer1", "role": "viewer", "is_active": True},
                },
            ),
            patch.object(
                api_client,
                "fetch_bundles",
                return_value={"count": 1, "bundles": [MOCK_BUNDLE]},
            ),
        ):
            at = AppTest.from_file(str(DASHBOARD_ENTRY), default_timeout=15).run()
            self.assertFalse(at.exception)
            at.text_input(key="login_username").set_value("viewer1")
            at.text_input(key="login_password").set_value("ViewerPass123")
            at.form_submit_button[0].click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["auth_user"]["username"], "viewer1")
            self.assertIn("Regency Teacup Trio", " ".join(m.value for m in at.markdown))

    def test_authenticated_admin_pages_and_analytics_render(self):
        with (
            patch.object(
                api_client, "fetch_bundles", return_value={"count": 1, "bundles": [MOCK_BUNDLE]}
            ),
            patch.object(
                api_client, "export_bundles_csv", return_value=b"bundle_id,name\nabc123,Regency\n"
            ),
            patch.object(
                api_client,
                "fetch_bundle_detail",
                return_value={"bundle": MOCK_BUNDLE, "events": []},
            ),
            patch.object(
                api_client, "fetch_customer_ids", return_value={"count": 1, "customer_ids": [17841]}
            ),
            patch.object(
                api_client,
                "fetch_decision_for_customer",
                return_value={
                    "customer_id": 17841,
                    "as_of": "2011-12-10",
                    "decision": "No offer",
                    "decision_reason": "Sample test reason",
                    "bundle": None,
                    "evidence": {
                        "customer_history": {
                            "total_orders": 5,
                            "total_spending": 250.0,
                            "days_since_last_order": 12,
                            "top_past_purchases": [],
                        },
                        "model_scores": {
                            "propensity_score": 0.35,
                            "propensity_tier": "Low",
                            "top_recommender_items": [],
                        },
                        "association_rule": None,
                        "warnings": ["Weak propensity"],
                    },
                },
            ),
            patch.object(api_client, "fetch_decision_backtest", return_value=MOCK_BACKTEST),
            patch.object(api_client, "fetch_overview", return_value=MOCK_OVERVIEW),
            patch.object(
                api_client,
                "post_prediction",
                return_value={
                    "propensity_score": 0.78,
                    "percentage": "78.00%",
                    "recommendation": "High Propensity: Offer a premium product bundle.",
                },
            ),
        ):
            at = AppTest.from_file(str(DASHBOARD_ENTRY), default_timeout=15)
            at.session_state["auth_token"] = "admin-tok"
            at.session_state["auth_user"] = {"username": "admin1", "role": "admin"}
            at.run()
            self.assertFalse(at.exception)

            for page_path in (
                "app_pages/create_bundle.py",
                "app_pages/decision_engine.py",
                "app_pages/manage_bundles.py",
                "app_pages/overview.py",
            ):
                at.switch_page(page_path).run()
                self.assertFalse(at.exception, msg=f"Exception on {page_path}: {at.exception}")

            at.switch_page("app_pages/propensity_prediction.py").run()
            self.assertFalse(at.exception)
            at.form_submit_button[0].click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.metric[0].value, "78.00%")
            self.assertTrue(at.success)


if __name__ == "__main__":
    unittest.main()
