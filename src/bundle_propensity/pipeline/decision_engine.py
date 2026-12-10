"""Bundle Decision Engine: decide best bundle (or No offer), explain with real evidence, and simulate profit."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from bundle_propensity.pipeline.features.customer_features import CUSTOMER_FEATURE_COLUMNS
from bundle_propensity.pipeline.features.product_features import FEATURE_COLUMNS, build_pair_features


@dataclass(frozen=True)
class DecisionPolicy:
    """Fixed pre-declared thresholds for bundle offer decisions (not tuned on backtest holdout)."""

    min_invoices: int = 2
    min_propensity_score: float = 0.40
    min_rule_confidence: float = 0.30
    min_rule_lift: float = 1.50
    min_item_probability: float = 0.15
    max_bundle_items: int = 3
    stale_days_warning: int = 180


DEFAULT_POLICY = DecisionPolicy()


def compute_single_customer_propensity_features(
    customer_rows: pd.DataFrame,
    as_of: pd.Timestamp,
) -> dict[str, float]:
    """Compute the 8 propensity model features for one customer strictly from pre-cutoff rows."""
    orders = int(customer_rows["InvoiceNo"].nunique())
    spend = float(customer_rows["Revenue"].sum())
    quantity = int(customer_rows["Quantity"].sum())
    unique_products = int(customer_rows["StockCode"].nunique())
    first_order = customer_rows["InvoiceDate"].min()
    last_order = customer_rows["InvoiceDate"].max()
    days_since_last = max(int((as_of - last_order).days), 0)
    active_days = max(int((last_order - first_order).days) + 1, 1)

    return {
        "total_orders": orders,
        "total_spend": spend,
        "total_quantity": quantity,
        "unique_products": unique_products,
        "avg_order_value": spend / max(orders, 1),
        "avg_items_per_order": quantity / max(orders, 1),
        "days_since_last_order": days_since_last,
        "purchase_frequency": orders / active_days,
    }


def parse_association_rules(rules_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Parse association rules CSV rows into structured antecedent/consequent sets."""
    required = {"antecedents", "consequents", "support", "confidence", "lift"}
    if rules_df.empty or not required.issubset(rules_df.columns):
        return []

    parsed: list[dict[str, Any]] = []
    for row in rules_df.itertuples(index=False):
        antecedents = tuple(
            code.strip() for code in str(row.antecedents).split(",") if code.strip()
        )
        consequents = tuple(
            code.strip() for code in str(row.consequents).split(",") if code.strip()
        )
        if not antecedents or not consequents:
            continue
        try:
            parsed.append(
                {
                    "antecedents": antecedents,
                    "antecedent_set": set(antecedents),
                    "consequents": consequents,
                    "consequent_set": set(consequents),
                    "support": float(row.support),
                    "confidence": float(row.confidence),
                    "lift": float(row.lift),
                }
            )
        except (TypeError, ValueError):
            continue
    return parsed


def _catalogue_lookup(catalogue_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for row in catalogue_df.itertuples(index=False):
        code = str(row.StockCode).strip()
        price = row.UnitPrice
        if pd.isna(price) or float(price) <= 0:
            continue
        lookup[code] = {
            "stock_code": code,
            "description": str(row.Description),
            "unit_price": float(price),
        }
    return lookup


def select_rule_bundle_codes(
    rule: dict[str, Any],
    prob_map: dict[str, float],
    catalogue_lookup: dict[str, dict[str, Any]],
    max_items: int = 3,
) -> list[str]:
    """Build a 2-3 item bundle from a matched association rule using valid priced items."""
    codes: list[str] = []
    for code in rule["consequents"]:
        if code in catalogue_lookup and code not in codes:
            codes.append(code)
    for code in sorted(
        rule["antecedents"],
        key=lambda c: prob_map.get(c, 0.0),
        reverse=True,
    ):
        if len(codes) >= max_items:
            break
        if code in catalogue_lookup and code not in codes:
            codes.append(code)
    return codes[:max_items]


def score_customer_items(
    history: pd.DataFrame,
    customer_id: int,
    recommender_artifact: dict[str, Any],
    as_of: pd.Timestamp,
) -> dict[str, float]:
    """Compute recommender probabilities for all eligible products for one customer."""
    eligible_codes = [str(code) for code in recommender_artifact.get("eligible_stock_codes", [])]
    if not eligible_codes:
        return {}
    pairs = pd.DataFrame(
        {
            "CustomerID": int(customer_id),
            "StockCode": eligible_codes,
        }
    )
    features = build_pair_features(history, pairs, as_of)
    feature_columns = recommender_artifact.get("feature_columns", FEATURE_COLUMNS)
    probabilities = recommender_artifact["model"].predict_proba(features[feature_columns])[:, 1]
    return {
        str(code): float(prob)
        for code, prob in zip(eligible_codes, probabilities)
    }


def _propensity_tier(score: float) -> str:
    if score >= 0.70:
        return "High"
    if score >= 0.40:
        return "Medium"
    return "Low"


def decide_customer_bundle(
    *,
    customer_id: int,
    history: pd.DataFrame,
    catalogue_df: pd.DataFrame,
    rules_df: pd.DataFrame,
    propensity_model: Any,
    recommender_artifact: dict[str, Any],
    as_of: pd.Timestamp,
    policy: DecisionPolicy = DEFAULT_POLICY,
    precomputed_item_probs: dict[str, float] | None = None,
    parsed_rules: list[dict[str, Any]] | None = None,
    catalogue_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Decide whether to offer a bundle or No offer, returning computed evidence."""
    pre_cutoff = history.loc[history["InvoiceDate"] < as_of]
    customer_rows = pre_cutoff.loc[pre_cutoff["CustomerID"].eq(customer_id)]
    if customer_rows.empty:
        return None

    prop_features = compute_single_customer_propensity_features(customer_rows, as_of)
    feature_df = pd.DataFrame([{col: prop_features[col] for col in CUSTOMER_FEATURE_COLUMNS}])
    classes = list(propensity_model.classes_)
    pos_idx = classes.index(1)
    propensity_score = float(propensity_model.predict_proba(feature_df)[0][pos_idx])

    first_date = customer_rows["InvoiceDate"].min()
    last_date = customer_rows["InvoiceDate"].max()
    by_product = (
        customer_rows.groupby(["StockCode", "Description"], dropna=False)
        .agg(
            quantity=("Quantity", "sum"),
            invoices=("InvoiceNo", "nunique"),
            spend=("Revenue", "sum"),
        )
        .reset_index()
        .sort_values(["invoices", "quantity", "spend"], ascending=False)
    )
    top_past_purchases = [
        {
            "stock_code": str(row.StockCode),
            "description": str(row.Description),
            "quantity": int(row.quantity),
            "invoices": int(row.invoices),
            "spend": float(row.spend),
        }
        for row in by_product.head(5).itertuples(index=False)
    ]

    warnings: list[str] = []
    if prop_features["total_orders"] < policy.min_invoices:
        warnings.append(
            f"Limited history: only {prop_features['total_orders']} historical invoice(s); "
            f"minimum {policy.min_invoices} required."
        )
    if prop_features["days_since_last_order"] > policy.stale_days_warning:
        warnings.append(
            f"Stale activity: last purchase was {prop_features['days_since_last_order']} days ago "
            f"(>{policy.stale_days_warning} days)."
        )
    if propensity_score < policy.min_propensity_score:
        warnings.append(
            f"Weak bundle propensity: score {propensity_score:.1%} is below the "
            f"{policy.min_propensity_score:.0%} offer threshold."
        )

    cat_map = catalogue_map if catalogue_map is not None else _catalogue_lookup(catalogue_df)
    rules_list = parsed_rules if parsed_rules is not None else parse_association_rules(rules_df)

    prob_map = (
        precomputed_item_probs
        if precomputed_item_probs is not None
        else score_customer_items(pre_cutoff, customer_id, recommender_artifact, as_of)
    )
    top_recommender_items = [
        {
            "stock_code": code,
            "description": cat_map[code]["description"] if code in cat_map else code,
            "unit_price": cat_map[code]["unit_price"] if code in cat_map else None,
            "probability": float(prob),
        }
        for code, prob in sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)[:5]
    ]

    prior_codes = set(customer_rows["StockCode"].astype(str))
    matched_rules = [
        rule
        for rule in rules_list
        if rule["antecedent_set"].issubset(prior_codes)
        and rule["confidence"] >= policy.min_rule_confidence
        and rule["lift"] >= policy.min_rule_lift
    ]

    best_candidate: dict[str, Any] | None = None
    for rule in matched_rules:
        bundle_codes = select_rule_bundle_codes(
            rule, prob_map, cat_map, max_items=policy.max_bundle_items
        )
        if len(bundle_codes) < 2:
            continue
        item_probs = [prob_map.get(code, 0.0) for code in bundle_codes]
        mean_prob = sum(item_probs) / len(item_probs)
        combined_score = (
            0.40 * propensity_score
            + 0.35 * min(mean_prob, 1.0)
            + 0.25 * min(rule["confidence"], 1.0)
        )
        candidate = {
            "rule": rule,
            "bundle_codes": bundle_codes,
            "mean_item_probability": float(mean_prob),
            "bundle_score": float(combined_score),
        }
        if best_candidate is None or candidate["bundle_score"] > best_candidate["bundle_score"]:
            best_candidate = candidate

    if best_candidate is None:
        warnings.append(
            "No matching association rule met minimum confidence/lift for this customer's prior purchases."
        )
    elif best_candidate["mean_item_probability"] < policy.min_item_probability:
        warnings.append(
            f"Candidate bundle mean recommender probability ({best_candidate['mean_item_probability']:.1%}) "
            f"is below the {policy.min_item_probability:.0%} minimum threshold."
        )

    can_offer = (
        prop_features["total_orders"] >= policy.min_invoices
        and propensity_score >= policy.min_propensity_score
        and best_candidate is not None
        and best_candidate["mean_item_probability"] >= policy.min_item_probability
    )

    rule_evidence = None
    if best_candidate is not None:
        rule = best_candidate["rule"]
        rule_evidence = {
            "antecedents": list(rule["antecedents"]),
            "consequents": list(rule["consequents"]),
            "antecedent_names": [
                cat_map[c]["description"] if c in cat_map else c for c in rule["antecedents"]
            ],
            "consequent_names": [
                cat_map[c]["description"] if c in cat_map else c for c in rule["consequents"]
            ],
            "support": rule["support"],
            "confidence": rule["confidence"],
            "lift": rule["lift"],
        }

    bundle_payload = None
    if can_offer and best_candidate is not None:
        items = [
            {
                "stock_code": code,
                "description": cat_map[code]["description"],
                "unit_price": cat_map[code]["unit_price"],
                "recommender_probability": float(prob_map.get(code, 0.0)),
                "purchased_before": code in prior_codes,
            }
            for code in best_candidate["bundle_codes"]
        ]
        bundle_payload = {
            "items": items,
            "bundle_price": round(sum(item["unit_price"] for item in items), 2),
            "bundle_score": round(best_candidate["bundle_score"], 4),
            "mean_item_probability": round(best_candidate["mean_item_probability"], 4),
        }
        decision = "Offer bundle"
        decision_reason = (
            f"Customer meets history ({prop_features['total_orders']} invoices) and "
            f"propensity ({propensity_score:.1%}) thresholds with matching co-purchase rule "
            f"(confidence {best_candidate['rule']['confidence']:.1%}, "
            f"lift {best_candidate['rule']['lift']:.2f})."
        )
    else:
        decision = "No offer"
        decision_reason = warnings[0] if warnings else "Evidence is below offer thresholds."

    return {
        "customer_id": int(customer_id),
        "as_of": str(as_of.date()),
        "decision": decision,
        "decision_reason": decision_reason,
        "bundle": bundle_payload,
        "evidence": {
            "customer_history": {
                "total_orders": prop_features["total_orders"],
                "total_spending": round(prop_features["total_spend"], 2),
                "total_quantity": prop_features["total_quantity"],
                "unique_products": prop_features["unique_products"],
                "avg_order_value": round(prop_features["avg_order_value"], 2),
                "days_since_last_order": prop_features["days_since_last_order"],
                "first_purchase_date": first_date.isoformat(),
                "last_purchase_date": last_date.isoformat(),
                "top_past_purchases": top_past_purchases,
            },
            "model_scores": {
                "propensity_score": round(propensity_score, 4),
                "propensity_tier": _propensity_tier(propensity_score),
                "bundle_mean_probability": (
                    round(best_candidate["mean_item_probability"], 4)
                    if best_candidate is not None
                    else None
                ),
                "top_recommender_items": top_recommender_items,
            },
            "association_rule": rule_evidence,
            "warnings": warnings,
            "policy_thresholds": asdict(policy),
        },
    }


def simulate_bundle_profit(
    *,
    bundle_price: float,
    discount_pct: float,
    gross_margin_pct: float,
    expected_uptake_pct: float,
    target_customers: int = 1,
) -> dict[str, Any]:
    """Estimate revenue and profit under explicit user assumptions (not a model prediction)."""
    if bundle_price < 0:
        raise ValueError("bundle_price must be non-negative.")
    if not (0.0 <= discount_pct <= 100.0):
        raise ValueError("discount_pct must be between 0 and 100.")
    if not (0.0 <= gross_margin_pct <= 100.0):
        raise ValueError("gross_margin_pct must be between 0 and 100.")
    if not (0.0 <= expected_uptake_pct <= 100.0):
        raise ValueError("expected_uptake_pct must be between 0 and 100.")
    if target_customers < 1:
        raise ValueError("target_customers must be at least 1.")

    discounted_price = bundle_price * (1.0 - discount_pct / 100.0)
    assumed_cost = bundle_price * (1.0 - gross_margin_pct / 100.0)
    unit_profit = discounted_price - assumed_cost
    expected_conversions = target_customers * (expected_uptake_pct / 100.0)
    expected_revenue = expected_conversions * discounted_price
    expected_profit = expected_conversions * unit_profit
    effective_margin_pct = (unit_profit / discounted_price * 100.0) if discounted_price > 0 else 0.0

    return {
        "is_user_assumption": True,
        "disclaimer": (
            "User-assumed simulation only — NOT a prediction. Online Retail II contains "
            "no product cost or discount-response data."
        ),
        "assumptions": {
            "bundle_price": round(bundle_price, 2),
            "discount_pct": round(discount_pct, 2),
            "gross_margin_pct": round(gross_margin_pct, 2),
            "expected_uptake_pct": round(expected_uptake_pct, 2),
            "target_customers": int(target_customers),
        },
        "results": {
            "discounted_bundle_price": round(discounted_price, 2),
            "assumed_unit_cost": round(assumed_cost, 2),
            "profit_per_accepted_bundle": round(unit_profit, 2),
            "effective_margin_after_discount_pct": round(effective_margin_pct, 2),
            "expected_conversions": round(expected_conversions, 2),
            "expected_revenue": round(expected_revenue, 2),
            "expected_profit": round(expected_profit, 2),
            "margin_positive": unit_profit > 0,
        },
    }
