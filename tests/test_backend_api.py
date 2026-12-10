import unittest

from bundle_propensity.api.dependencies import get_analytics_service, get_propensity_service
from bundle_propensity.api.main import create_app
from bundle_propensity.api.schemas.prediction import CustomerData
from bundle_propensity.api.services.recommendation_service import (
    customer_analytics,
    customer_ids,
    personalized_recommendations,
    product_page,
)


class TestBackendServices(unittest.TestCase):
    def test_fastapi_app_routes_registered(self):
        app = create_app()
        paths = set(app.openapi()["paths"].keys())
        expected = {
            "/",
            "/health",
            "/predict",
            "/history",
            "/history.csv",
            "/products",
            "/products/export.csv",
            "/customers",
            "/customers/{customer_id}",
            "/customers/{customer_id}/history",
            "/customers/{customer_id}/history.csv",
            "/customers/{customer_id}/recommendations",
            "/metrics",
            "/rules",
            "/test-predictions.csv",
            "/analytics/overview",
            "/analytics/eda",
            "/analytics/features",
            "/analytics/pca",
            "/analytics/feature-importance",
            "/analytics/model-comparison",
            "/analytics/evaluation",
            "/auth/login",
            "/auth/me",
            "/auth/users",
            "/bundles",
            "/bundles/generate",
            "/bundles/export.csv",
            "/bundles/{bundle_id}",
            "/bundles/{bundle_id}/approve",
            "/bundles/{bundle_id}/archive",
            "/decision-engine/customers/{customer_id}",
            "/decision-engine/backtest",
            "/decision-engine/simulate",
            "/assistant/chat",
            "/assistant/history",
            "/assistant/sessions",
        }
        self.assertTrue(expected.issubset(paths))

    def test_propensity_scoring_real_model(self):
        service = get_propensity_service()
        self.assertTrue(service.is_loaded)
        payload = CustomerData(
            total_orders=8,
            total_spend=2500.0,
            total_quantity=100,
            unique_products=30,
            avg_order_value=312.5,
            avg_items_per_order=12.5,
            days_since_last_order=15,
            purchase_frequency=0.2,
        )
        result = service.score_customer(payload.model_dump())
        self.assertGreaterEqual(result["propensity_score"], 0.0)
        self.assertLessEqual(result["propensity_score"], 1.0)
        self.assertIn("Propensity", str(result["recommendation"]))

    def test_analytics_service_reports(self):
        analytics = get_analytics_service()
        overview = analytics.get_overview()
        self.assertGreater(overview["customer_records"], 0)
        self.assertIn("best_model", overview["metrics"])
        self.assertTrue(analytics.get_eda_report())
        self.assertTrue(analytics.get_model_comparison())
        self.assertGreater(analytics.get_rules(limit=5)["count"], 0)

    def test_catalogue_and_customer_recommendations(self):
        products = product_page(page=1, page_size=10)
        self.assertEqual(len(products["products"]), 10)
        self.assertGreater(products["total_products"], 0)

        ids = customer_ids(limit=5)
        self.assertTrue(len(ids) > 0)
        cid = ids[0]
        summary = customer_analytics(cid)
        self.assertIsNotNone(summary)
        recs = personalized_recommendations(cid, top_n=5)
        self.assertIsNotNone(recs)
        self.assertIn(recs["status"], {"ready", "insufficient_history", "no_eligible_products"})


if __name__ == "__main__":
    unittest.main()
