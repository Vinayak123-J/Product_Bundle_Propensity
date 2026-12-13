import unittest

import numpy as np
import pandas as pd

from bundle_propensity.api.dependencies import get_propensity_service
from bundle_propensity.api.services.decision_engine_service import DecisionEngineService
from bundle_propensity.api.services.recommendation_service import load_transactions
from bundle_propensity.pipeline.backtest_decision_engine import run_leakage_free_backtest
from bundle_propensity.pipeline.decision_engine import (
    simulate_bundle_profit,
)


def _synthetic_transactions(future_variant: str = "normal") -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    inv_id = 1000
    base_date = pd.Timestamp("2025-01-01")

    # 180 days of pre-cutoff history with clear co-purchases (A+B, C+D)
    for day_offset in range(0, 180, 3):
        dt = base_date + pd.Timedelta(days=day_offset)
        for cid in range(1, 21):
            inv_id += 1
            if cid % 2 == 0:
                rows.append((str(inv_id), "SKU_A", "Item A", 2, 5.0, cid, dt))
                rows.append((str(inv_id), "SKU_B", "Item B", 1, 7.0, cid, dt))
                if day_offset % 6 == 0:
                    rows.append((str(inv_id), "SKU_E", "Item E", 1, 4.0, cid, dt))
            else:
                rows.append((str(inv_id), "SKU_C", "Item C", 1, 6.0, cid, dt))
                # Ensure odd customers only buy single items in the later history window so both classes exist
                if day_offset < 120 and rng.random() > 0.35:
                    rows.append((str(inv_id), "SKU_D", "Item D", 1, 8.0, cid, dt))

    # 30-day holdout period (>= day 180)
    future_start = base_date + pd.Timedelta(days=181)
    if future_variant == "normal":
        for cid in range(1, 11):
            inv_id += 1
            rows.append((str(inv_id), "SKU_A", "Item A", 1, 5.0, cid, future_start))
            rows.append((str(inv_id), "SKU_B", "Item B", 1, 7.0, cid, future_start))
    elif future_variant == "extreme_leak_probe":
        # Inject completely different future products, huge quantities, and extra days
        for cid in range(1, 21):
            inv_id += 1
            rows.append(
                (
                    str(inv_id),
                    "LEAK_999",
                    "Future Only Item",
                    500,
                    999.0,
                    cid,
                    future_start + pd.Timedelta(days=5),
                )
            )
            rows.append(
                (
                    str(inv_id),
                    "LEAK_888",
                    "Future Only Pair",
                    500,
                    999.0,
                    cid,
                    future_start + pd.Timedelta(days=5),
                )
            )

    df = pd.DataFrame(
        rows,
        columns=[
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "UnitPrice",
            "CustomerID",
            "InvoiceDate",
        ],
    )
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    return df


class TestDecisionEngineAndLeakage(unittest.TestCase):
    def test_backtest_does_not_leak_future_data(self):
        tx_normal = _synthetic_transactions("normal")
        tx_extreme = _synthetic_transactions("extreme_leak_probe")

        cutoff = pd.Timestamp("2025-01-01") + pd.Timedelta(days=180)
        res_normal = run_leakage_free_backtest(tx_normal, backtest_start=cutoff, min_support=0.15)
        res_extreme = run_leakage_free_backtest(tx_extreme, backtest_start=cutoff, min_support=0.15)

        # Pre-cutoff artifacts and offer decisions must be 100% identical despite altered future data.
        self.assertEqual(
            res_normal["backtest_window"]["pre_cutoff_rules_count"],
            res_extreme["backtest_window"]["pre_cutoff_rules_count"],
        )
        self.assertEqual(
            res_normal["backtest_window"]["best_seller_bundle_codes"],
            res_extreme["backtest_window"]["best_seller_bundle_codes"],
        )
        self.assertNotIn("LEAK_999", res_extreme["backtest_window"]["best_seller_bundle_codes"])
        self.assertEqual(
            res_normal["backtest_window"]["evaluated_active_customers"],
            res_extreme["backtest_window"]["evaluated_active_customers"],
        )
        for strat_a, strat_b in zip(res_normal["strategies"], res_extreme["strategies"]):
            self.assertEqual(strat_a["strategy"], strat_b["strategy"])
            self.assertEqual(strat_a["offers_made"], strat_b["offers_made"])
            self.assertEqual(strat_a["coverage"], strat_b["coverage"])
            self.assertEqual(strat_a["avg_bundle_price"], strat_b["avg_bundle_price"])

    def test_live_decision_engine_decide_and_no_offer_gating(self):
        service = DecisionEngineService(get_propensity_service())
        tx = load_transactions()
        invoice_counts = tx.groupby("CustomerID")["InvoiceNo"].nunique()
        single_invoice_cid = int(invoice_counts[invoice_counts == 1].index[0])
        active_cid = int(invoice_counts.idxmax())

        no_offer_res = service.decide_for_customer(single_invoice_cid)
        self.assertIsNotNone(no_offer_res)
        self.assertEqual(no_offer_res["decision"], "No offer")
        self.assertIsNone(no_offer_res["bundle"])
        self.assertTrue(no_offer_res["evidence"]["warnings"])

        active_res = service.decide_for_customer(active_cid)
        self.assertIsNotNone(active_res)
        self.assertIn(active_res["decision"], {"Offer bundle", "No offer"})
        self.assertIn("customer_history", active_res["evidence"])
        self.assertIn("model_scores", active_res["evidence"])

    def test_simulate_profit_explicitly_marks_user_assumptions(self):
        sim = simulate_bundle_profit(
            bundle_price=20.0,
            discount_pct=10.0,
            gross_margin_pct=40.0,
            expected_uptake_pct=25.0,
            target_customers=100,
        )
        self.assertTrue(sim["is_user_assumption"])
        self.assertIn("NOT a prediction", sim["disclaimer"])
        self.assertEqual(sim["results"]["discounted_bundle_price"], 18.0)
        self.assertEqual(sim["results"]["assumed_unit_cost"], 12.0)
        self.assertEqual(sim["results"]["profit_per_accepted_bundle"], 6.0)
        self.assertEqual(sim["results"]["expected_conversions"], 25.0)
        self.assertEqual(sim["results"]["expected_revenue"], 450.0)
        self.assertEqual(sim["results"]["expected_profit"], 150.0)


if __name__ == "__main__":
    unittest.main()
