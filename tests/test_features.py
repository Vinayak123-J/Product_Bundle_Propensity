import pickle
import unittest

import pandas as pd

from bundle_propensity.config import PROJECT_ROOT, get_settings
from bundle_propensity.pipeline.data.cleanse import clean_retail_dataframe
from bundle_propensity.pipeline.features.customer_features import (
    CUSTOMER_FEATURE_COLUMNS,
    build_customer_bundle_dataset,
)
from bundle_propensity.pipeline.features.product_features import (
    FEATURE_COLUMNS,
    build_pair_features,
)


class TestConfigAndPaths(unittest.TestCase):
    def test_config_points_to_root_data_and_artifacts(self):
        settings = get_settings()
        self.assertEqual(settings.data_dir, PROJECT_ROOT / "data")
        self.assertEqual(settings.models_dir, PROJECT_ROOT / "models")
        self.assertEqual(settings.reports_dir, PROJECT_ROOT / "reports")
        self.assertEqual(settings.cleaned_transactions_path.parent, PROJECT_ROOT / "data/processed")

    def test_optional_platform_outputs(self):
        settings = get_settings()
        if not settings.propensity_model_path.exists():
            self.skipTest("Generate optional platform artifacts with scripts/run_pipeline.py")
        self.assertTrue(settings.raw_retail_path.exists())
        self.assertTrue(settings.cleaned_transactions_path.exists())
        self.assertTrue(settings.customer_features_path.exists())
        self.assertTrue(settings.product_catalogue_path.exists())
        self.assertTrue(settings.propensity_model_path.exists())
        self.assertTrue(settings.recommender_model_path.exists())
        self.assertTrue(settings.feature_scalers_path.exists())
        self.assertTrue(settings.model_metrics_path.exists())
        self.assertTrue(settings.association_rules_path.exists())

    def test_all_three_pickle_models_load(self):
        settings = get_settings()
        for path in (
            settings.propensity_model_path,
            settings.recommender_model_path,
            settings.feature_scalers_path,
        ):
            if not path.exists():
                self.skipTest("Optional platform model unavailable")
            with path.open("rb") as f:
                obj = pickle.load(f)
            self.assertIsNotNone(obj)


class TestDataCleansingAndFeatures(unittest.TestCase):
    def test_clean_retail_dataframe_filters_invalid_rows(self):
        raw = pd.DataFrame(
            [
                {
                    "Invoice": "536365",
                    "StockCode": "85123A",
                    "Description": "HEART T-LIGHT HOLDER",
                    "Quantity": 6,
                    "InvoiceDate": "2010-12-01 08:26:00",
                    "Price": 2.55,
                    "Customer ID": 17850.0,
                    "Country": "United Kingdom",
                },
                {
                    "Invoice": "536365",
                    "StockCode": "85123A",
                    "Description": "HEART T-LIGHT HOLDER",
                    "Quantity": 6,
                    "InvoiceDate": "2010-12-01 08:26:00",
                    "Price": 2.55,
                    "Customer ID": 17850.0,
                    "Country": "United Kingdom",
                },
                {
                    "Invoice": "C536379",
                    "StockCode": "D",
                    "Description": "Discount",
                    "Quantity": -1,
                    "InvoiceDate": "2010-12-01 09:41:00",
                    "Price": 27.5,
                    "Customer ID": 14527.0,
                    "Country": "United Kingdom",
                },
                {
                    "Invoice": "536366",
                    "StockCode": "22633",
                    "Description": None,
                    "Quantity": 0,
                    "InvoiceDate": "2010-12-01 08:28:00",
                    "Price": 1.85,
                    "Customer ID": 17850.0,
                    "Country": "United Kingdom",
                },
            ]
        )
        cleaned = clean_retail_dataframe(raw)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0]["CustomerID"], 17850)
        self.assertAlmostEqual(float(cleaned.iloc[0]["Revenue"]), 15.30, places=2)

    def test_build_customer_bundle_dataset_and_pair_features(self):
        tx = pd.DataFrame(
            [
                {
                    "InvoiceNo": "1",
                    "StockCode": "A",
                    "Quantity": 2,
                    "UnitPrice": 5.0,
                    "Revenue": 10.0,
                    "CustomerID": 100,
                    "InvoiceDate": "2011-01-01",
                },
                {
                    "InvoiceNo": "2",
                    "StockCode": "B",
                    "Quantity": 1,
                    "UnitPrice": 8.0,
                    "Revenue": 8.0,
                    "CustomerID": 100,
                    "InvoiceDate": "2011-02-01",
                },
                {
                    "InvoiceNo": "3",
                    "StockCode": "A",
                    "Quantity": 3,
                    "UnitPrice": 5.0,
                    "Revenue": 15.0,
                    "CustomerID": 200,
                    "InvoiceDate": "2011-02-15",
                },
                {
                    "InvoiceNo": "4",
                    "StockCode": "A",
                    "Quantity": 1,
                    "UnitPrice": 5.0,
                    "Revenue": 5.0,
                    "CustomerID": 100,
                    "InvoiceDate": "2011-06-01",
                },
                {
                    "InvoiceNo": "4",
                    "StockCode": "B",
                    "Quantity": 2,
                    "UnitPrice": 8.0,
                    "Revenue": 16.0,
                    "CustomerID": 100,
                    "InvoiceDate": "2011-06-01",
                },
                {
                    "InvoiceNo": "5",
                    "StockCode": "C",
                    "Quantity": 1,
                    "UnitPrice": 12.0,
                    "Revenue": 12.0,
                    "CustomerID": 200,
                    "InvoiceDate": "2011-06-10",
                },
            ]
        )
        tx["InvoiceDate"] = pd.to_datetime(tx["InvoiceDate"])

        customer_df = build_customer_bundle_dataset(tx, split_quantile=0.55)
        for col in CUSTOMER_FEATURE_COLUMNS:
            self.assertIn(col, customer_df.columns)
        target_map = dict(zip(customer_df["CustomerID"], customer_df["bundle_purchased"]))
        self.assertEqual(target_map[100], 1)
        self.assertEqual(target_map[200], 0)

        pairs = pd.DataFrame({"CustomerID": [100, 100], "StockCode": ["A", "C"]})
        pair_features = build_pair_features(tx, pairs, pd.Timestamp("2011-07-01"))
        self.assertEqual(len(pair_features), 2)
        for col in FEATURE_COLUMNS:
            self.assertIn(col, pair_features.columns)


if __name__ == "__main__":
    unittest.main()
