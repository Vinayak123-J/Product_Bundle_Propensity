import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

import api_client  # noqa: E402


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


class TestStreamlitApp(unittest.TestCase):
    def test_overview_and_prediction_pages_render_without_exception(self):
        with (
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
            at = AppTest.from_file(str(FRONTEND_DIR / "streamlit_app.py"), default_timeout=15).run()
            self.assertFalse(at.exception)
            self.assertEqual(at.metric[0].value, "5,294")

            at.switch_page("app_pages/propensity_prediction.py").run()
            self.assertFalse(at.exception)
            at.form_submit_button[0].click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.metric[0].value, "78.00%")
            self.assertTrue(at.success)


if __name__ == "__main__":
    unittest.main()
