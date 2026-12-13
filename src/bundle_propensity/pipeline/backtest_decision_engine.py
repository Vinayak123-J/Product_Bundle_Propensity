"""Leakage-free temporal backtest for the Bundle Decision Engine."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from bundle_propensity.config import get_settings
from bundle_propensity.pipeline.data.loader import load_cleaned_transactions
from bundle_propensity.pipeline.decision_engine import (
    DEFAULT_POLICY,
    DecisionPolicy,
    decide_customer_bundle,
    parse_association_rules,
    select_rule_bundle_codes,
)
from bundle_propensity.pipeline.features.customer_features import (
    CUSTOMER_FEATURE_COLUMNS,
    build_customer_bundle_dataset,
)
from bundle_propensity.pipeline.features.product_features import (
    FEATURE_COLUMNS,
    build_pair_features,
)
from bundle_propensity.pipeline.train_recommender import (
    ACTIVE_CUSTOMER_DAYS,
    HORIZON_DAYS,
    MIN_HISTORY_DAYS,
    MIN_PRODUCT_INVOICES,
    NEGATIVES_PER_CUSTOMER,
    RANDOM_STATE,
    snapshot_pairs,
)


def _build_pre_cutoff_catalogue(history: pd.DataFrame) -> pd.DataFrame:
    ordered = history.sort_values("InvoiceDate")
    descriptions = (
        ordered.groupby("StockCode")["Description"]
        .agg(lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown")
        .rename("Description")
    )
    sales = ordered.groupby("StockCode", sort=False).agg(
        UnitPrice=("UnitPrice", "last"),
        TotalQuantitySold=("Quantity", "sum"),
        NumberOfInvoices=("InvoiceNo", "nunique"),
        NumberOfUniqueCustomers=("CustomerID", "nunique"),
        TotalRevenue=("Revenue", "sum"),
    )
    cat = descriptions.to_frame().join(sales, how="left").reset_index()
    return cat.sort_values(["TotalQuantitySold", "TotalRevenue"], ascending=False)


def _mine_pre_cutoff_rules(
    history: pd.DataFrame,
    min_support: float = 0.02,
    top_n_products: int = 300,
) -> pd.DataFrame:
    top_codes = history["StockCode"].value_counts().head(top_n_products).index
    basket = (
        history[history["StockCode"].isin(top_codes)]
        .groupby(["InvoiceNo", "StockCode"])["Quantity"]
        .sum()
        .unstack(fill_value=0)
        .gt(0)
    )
    if basket.empty:
        return pd.DataFrame()
    fp_items = fpgrowth(basket, min_support=min_support, use_colnames=True)
    if fp_items.empty:
        return pd.DataFrame()
    rules = association_rules(fp_items, metric="lift", min_threshold=1.0)
    if rules.empty:
        return pd.DataFrame()
    rules = rules.sort_values(["lift", "confidence", "support"], ascending=False)
    rules["antecedents"] = rules["antecedents"].apply(
        lambda values: ", ".join(sorted(map(str, values)))
    )
    rules["consequents"] = rules["consequents"].apply(
        lambda values: ", ".join(sorted(map(str, values)))
    )
    return rules


def _train_pre_cutoff_propensity_model(history: pd.DataFrame) -> RandomForestClassifier | Pipeline:
    dataset = build_customer_bundle_dataset(history, split_quantile=0.80)
    X = dataset[CUSTOMER_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    y = dataset["bundle_purchased"].astype(int)
    if y.nunique() < 2:
        raise ValueError("Pre-cutoff history lacks both classes for propensity training.")
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


def _train_pre_cutoff_recommender(history: pd.DataFrame) -> dict[str, Any]:
    first_date = history["InvoiceDate"].min().normalize()
    last_date = history["InvoiceDate"].max().normalize()
    snapshots = pd.date_range(
        first_date + pd.Timedelta(days=MIN_HISTORY_DAYS),
        last_date - pd.Timedelta(days=HORIZON_DAYS),
        freq=f"{HORIZON_DAYS}D",
    )
    if len(snapshots) < 2:
        raise ValueError("Not enough pre-cutoff history to fit backtest recommender.")

    rng = np.random.default_rng(RANDOM_STATE)
    frames = []
    for cutoff in snapshots:
        frame = snapshot_pairs(history, cutoff, rng)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise ValueError("Pre-cutoff recommender produced zero training samples.")

    samples = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    samples[FEATURE_COLUMNS] = samples[FEATURE_COLUMNS].fillna(0)

    model = HistGradientBoostingClassifier(
        max_iter=160,
        learning_rate=0.08,
        max_leaf_nodes=24,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )
    model.fit(
        samples[FEATURE_COLUMNS],
        samples["target"].astype(int),
        sample_weight=samples["sample_weight"],
    )
    eligible = (
        history.groupby("StockCode")["InvoiceNo"]
        .nunique()
        .loc[lambda s: s >= MIN_PRODUCT_INVOICES]
        .index.astype(str)
        .tolist()
    )
    return {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "eligible_stock_codes": eligible,
        "training_cutoff": str(history["InvoiceDate"].max()),
        "forecast_horizon_days": HORIZON_DAYS,
        "min_product_invoice_count": MIN_PRODUCT_INVOICES,
        "negatives_per_customer": NEGATIVES_PER_CUSTOMER,
    }


def _evaluate_strategy(
    name: str,
    offers: list[tuple[int, list[str], float]],
    total_customers: int,
    actual_bought: dict[int, set[str]],
) -> dict[str, Any]:
    offers_made = len(offers)
    hits_any = 0
    hits_multi = 0
    prices: list[float] = []
    for cid, codes, price in offers:
        bought = actual_bought.get(cid, set())
        overlap = len(set(codes).intersection(bought))
        if overlap >= 1:
            hits_any += 1
        if overlap >= 2:
            hits_multi += 1
        prices.append(price)

    return {
        "strategy": name,
        "customers_evaluated": int(total_customers),
        "offers_made": int(offers_made),
        "no_offer_count": int(total_customers - offers_made),
        "coverage": round(offers_made / total_customers, 4) if total_customers else 0.0,
        "hits_any_item": int(hits_any),
        "hits_multi_item": int(hits_multi),
        "hit_rate": round(hits_any / total_customers, 4) if total_customers else 0.0,
        "precision": round(hits_any / offers_made, 4) if offers_made else 0.0,
        "multi_item_precision": round(hits_multi / offers_made, 4) if offers_made else 0.0,
        "avg_bundle_price": round(float(np.mean(prices)), 2) if prices else 0.0,
    }


def run_leakage_free_backtest(
    transactions: pd.DataFrame,
    *,
    holdout_days: int = 30,
    backtest_start: pd.Timestamp | None = None,
    policy: DecisionPolicy = DEFAULT_POLICY,
    min_support: float = 0.02,
) -> dict[str, Any]:
    """Backtest Decision Engine vs Best-sellers and Rules-only strictly without future leakage."""
    tx = transactions.copy()
    if "Revenue" not in tx.columns:
        tx["Revenue"] = tx["Quantity"] * tx["UnitPrice"]
    tx["StockCode"] = tx["StockCode"].astype(str).str.strip()
    tx["InvoiceNo"] = tx["InvoiceNo"].astype(str).str.strip()

    max_date = tx["InvoiceDate"].max()
    if backtest_start is None:
        backtest_start = max_date.normalize() - pd.Timedelta(days=holdout_days)
    else:
        backtest_start = pd.Timestamp(backtest_start)

    history = tx.loc[tx["InvoiceDate"] < backtest_start].copy()
    future = tx.loc[tx["InvoiceDate"] >= backtest_start].copy()
    if history.empty or future.empty:
        raise ValueError("Holdout split produced an empty history or future window.")

    # All artifacts below are derived EXCLUSIVELY from `history` (< backtest_start).
    pre_catalogue = _build_pre_cutoff_catalogue(history)
    pre_rules_df = _mine_pre_cutoff_rules(history, min_support=min_support)
    parsed_rules = parse_association_rules(pre_rules_df)
    propensity_model = _train_pre_cutoff_propensity_model(history)
    recommender_artifact = _train_pre_cutoff_recommender(history)

    catalogue_map = {
        str(row.StockCode).strip(): {
            "stock_code": str(row.StockCode).strip(),
            "description": str(row.Description),
            "unit_price": float(row.UnitPrice),
        }
        for row in pre_catalogue.itertuples(index=False)
        if pd.notna(row.UnitPrice) and float(row.UnitPrice) > 0
    }

    last_purchase_by_customer = history.groupby("CustomerID")["InvoiceDate"].max()
    active_customers = sorted(
        int(cid)
        for cid, last_dt in last_purchase_by_customer.items()
        if (backtest_start - last_dt).days <= ACTIVE_CUSTOMER_DAYS
    )
    if not active_customers:
        raise ValueError("No active pre-cutoff customers found for backtest evaluation.")

    # Batch-score recommender probabilities only for rule-referenced StockCodes across cohort
    rule_codes = sorted(
        {
            code
            for rule in parsed_rules
            for code in (*rule["antecedents"], *rule["consequents"])
            if code in set(recommender_artifact["eligible_stock_codes"])
        }
    )
    prob_lookup: dict[int, dict[str, float]] = {cid: {} for cid in active_customers}
    if rule_codes:
        pair_df = pd.MultiIndex.from_product(
            [active_customers, rule_codes], names=["CustomerID", "StockCode"]
        ).to_frame(index=False)
        features = build_pair_features(history, pair_df, backtest_start)
        feature_cols = recommender_artifact["feature_columns"]
        probs = recommender_artifact["model"].predict_proba(features[feature_cols])[:, 1]
        for cid, code, prob in zip(
            features["CustomerID"].to_numpy(),
            features["StockCode"].to_numpy(),
            probs,
        ):
            prob_lookup[int(cid)][str(code)] = float(prob)

    prior_by_customer = (
        history.groupby("CustomerID")["StockCode"]
        .agg(lambda values: set(values.astype(str)))
        .to_dict()
    )

    decision_offers: list[tuple[int, list[str], float]] = []
    rules_only_offers: list[tuple[int, list[str], float]] = []

    for cid in active_customers:
        result = decide_customer_bundle(
            customer_id=cid,
            history=history,
            catalogue_df=pre_catalogue,
            rules_df=pre_rules_df,
            propensity_model=propensity_model,
            recommender_artifact=recommender_artifact,
            as_of=backtest_start,
            policy=policy,
            precomputed_item_probs=prob_lookup.get(cid, {}),
            parsed_rules=parsed_rules,
            catalogue_map=catalogue_map,
        )
        if result is not None and result["decision"] == "Offer bundle" and result["bundle"]:
            codes = [item["stock_code"] for item in result["bundle"]["items"]]
            decision_offers.append((cid, codes, float(result["bundle"]["bundle_price"])))

        # Baseline (b): association rules only (no propensity/recommender filtering)
        prior_codes = prior_by_customer.get(cid, set())
        matched = [
            rule
            for rule in parsed_rules
            if rule["antecedent_set"].issubset(prior_codes)
            and rule["confidence"] >= policy.min_rule_confidence
            and rule["lift"] >= policy.min_rule_lift
        ]
        if matched:
            best_rule = max(matched, key=lambda r: (r["confidence"], r["lift"], r["support"]))
            codes = select_rule_bundle_codes(
                best_rule, {}, catalogue_map, max_items=policy.max_bundle_items
            )
            if len(codes) >= 2:
                price = round(sum(catalogue_map[c]["unit_price"] for c in codes), 2)
                rules_only_offers.append((cid, codes, price))

    # Baseline (a): best-sellers bundle (top 3 pre-cutoff best-sellers offered to everyone)
    best_seller_codes = [
        str(row.StockCode).strip()
        for row in pre_catalogue.itertuples(index=False)
        if str(row.StockCode).strip() in catalogue_map
    ][: policy.max_bundle_items]
    best_seller_price = round(sum(catalogue_map[c]["unit_price"] for c in best_seller_codes), 2)
    best_seller_offers = (
        [(cid, best_seller_codes, best_seller_price) for cid in active_customers]
        if len(best_seller_codes) >= 2
        else []
    )

    actual_bought = (
        future.groupby("CustomerID")["StockCode"]
        .agg(lambda values: set(values.astype(str)))
        .to_dict()
    )
    total_eval = len(active_customers)
    future_buyers = len(set(active_customers).intersection(actual_bought.keys()))

    comparisons = [
        _evaluate_strategy("Decision Engine", decision_offers, total_eval, actual_bought),
        _evaluate_strategy("Best-sellers only", best_seller_offers, total_eval, actual_bought),
        _evaluate_strategy("Association rules only", rules_only_offers, total_eval, actual_bought),
    ]

    return {
        "backtest_window": {
            "history_start": str(history["InvoiceDate"].min().date()),
            "history_end": str(history["InvoiceDate"].max().date()),
            "backtest_start": str(backtest_start.date()),
            "backtest_end": str(max_date.date()),
            "holdout_days": int(holdout_days),
            "history_rows": int(len(history)),
            "future_rows": int(len(future)),
            "evaluated_active_customers": int(total_eval),
            "customers_with_future_purchase": int(future_buyers),
            "pre_cutoff_rules_count": int(len(parsed_rules)),
            "best_seller_bundle_codes": best_seller_codes,
            "best_seller_bundle_names": [
                catalogue_map[c]["description"] for c in best_seller_codes
            ],
        },
        "leakage_guarantee": (
            "Propensity model, 30-day recommender, association rules, product catalogue, "
            "and best-sellers were built strictly from transactions before backtest_start "
            "using fixed pre-declared thresholds."
        ),
        "strategies": comparisons,
    }


def generate_and_save_backtest(output_path: Path | None = None) -> dict[str, Any]:
    """Run leakage-free backtest on cleaned retail data and persist JSON report."""
    settings = get_settings()
    target_path = output_path or settings.decision_engine_backtest_path
    transactions = load_cleaned_transactions()
    report = run_leakage_free_backtest(transactions, holdout_days=30)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(report, indent=4), encoding="utf-8")
    logging.getLogger(__name__).info("%s %s", "Saved Decision Engine backtest report:", target_path)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate_and_save_backtest()
