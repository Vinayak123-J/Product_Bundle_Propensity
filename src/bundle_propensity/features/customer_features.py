"""Customer-level bundle propensity feature engineering with temporal splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

CUSTOMER_FEATURE_COLUMNS = [
    "total_orders",
    "total_spend",
    "total_quantity",
    "unique_products",
    "avg_order_value",
    "avg_items_per_order",
    "days_since_last_order",
    "purchase_frequency",
]


def build_customer_bundle_dataset(
    transactions: pd.DataFrame,
    split_quantile: float = 0.80,
) -> pd.DataFrame:
    """Create historical customer features and future multi-product bundle labels."""
    df = transactions.copy()
    if "Revenue" not in df.columns:
        df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    cutoff = df["InvoiceDate"].quantile(split_quantile)
    historical = df.loc[df["InvoiceDate"] < cutoff].copy()
    future = df.loc[df["InvoiceDate"] >= cutoff].copy()

    if historical.empty or future.empty:
        raise ValueError("Temporal split produced an empty historical or future window.")

    customer_features = historical.groupby("CustomerID").agg(
        total_orders=("InvoiceNo", "nunique"),
        total_spend=("Revenue", "sum"),
        total_quantity=("Quantity", "sum"),
        unique_products=("StockCode", "nunique"),
        first_order=("InvoiceDate", "min"),
        last_order=("InvoiceDate", "max"),
    )

    customer_features["avg_order_value"] = (
        customer_features["total_spend"] / customer_features["total_orders"]
    )
    customer_features["avg_items_per_order"] = (
        customer_features["total_quantity"] / customer_features["total_orders"]
    )
    customer_features["days_since_last_order"] = (
        cutoff - customer_features["last_order"]
    ).dt.days

    active_days = (customer_features["last_order"] - customer_features["first_order"]).dt.days + 1
    customer_features["purchase_frequency"] = (
        customer_features["total_orders"] / active_days.clip(lower=1)
    )
    customer_features["observation_end"] = customer_features["last_order"].dt.strftime("%Y-%m-%d")

    future_baskets = future.groupby(["CustomerID", "InvoiceNo"])["StockCode"].nunique()
    future_bundle_customers = (
        future_baskets[future_baskets >= 2].index.get_level_values("CustomerID").unique()
    )
    customer_features["bundle_purchased"] = (
        customer_features.index.isin(future_bundle_customers).astype(int)
    )

    customer_features = (
        customer_features.drop(columns=["first_order", "last_order"])
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .reset_index()
    )
    return customer_features
