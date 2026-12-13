"""Pairwise customer-product feature builder shared across training and serving."""

from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = [
    "customer_orders",
    "customer_spend",
    "customer_quantity",
    "customer_unique_products",
    "customer_avg_order_value",
    "customer_purchase_frequency",
    "customer_recency_days",
    "customer_orders_90d",
    "customer_spend_90d",
    "product_quantity_sold",
    "product_invoice_count",
    "product_customer_count",
    "product_unit_price",
    "product_recency_days",
    "product_quantity_90d",
    "customer_product_quantity",
    "customer_product_invoice_count",
    "customer_product_recency_days",
    "customer_product_unit_price",
    "customer_has_purchased_before",
]


def build_pair_features(
    history: pd.DataFrame,
    pairs: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Build customer/product predictors from transactions strictly before as_of."""
    history = history.loc[history["InvoiceDate"] < as_of]
    if history.empty:
        raise ValueError("No historical transactions exist before the requested cutoff.")

    customer = history.groupby("CustomerID", sort=False).agg(
        customer_orders=("InvoiceNo", "nunique"),
        customer_spend=("Revenue", "sum"),
        customer_quantity=("Quantity", "sum"),
        customer_unique_products=("StockCode", "nunique"),
        customer_first_date=("InvoiceDate", "min"),
        customer_last_date=("InvoiceDate", "max"),
    )
    customer["customer_avg_order_value"] = customer["customer_spend"] / customer[
        "customer_orders"
    ].clip(lower=1)
    active_days = (as_of - customer["customer_first_date"]).dt.days.clip(lower=1)
    customer["customer_purchase_frequency"] = customer["customer_orders"] * 30 / active_days
    customer["customer_recency_days"] = (as_of - customer["customer_last_date"]).dt.days.clip(
        lower=0
    )

    recent_customer = (
        history.loc[history["InvoiceDate"] >= as_of - pd.Timedelta(days=90)]
        .groupby("CustomerID", sort=False)
        .agg(
            customer_orders_90d=("InvoiceNo", "nunique"),
            customer_spend_90d=("Revenue", "sum"),
        )
    )
    customer = customer.join(recent_customer)

    product = history.groupby("StockCode", sort=False).agg(
        product_quantity_sold=("Quantity", "sum"),
        product_invoice_count=("InvoiceNo", "nunique"),
        product_customer_count=("CustomerID", "nunique"),
        product_unit_price=("UnitPrice", "mean"),
        product_last_date=("InvoiceDate", "max"),
    )
    product["product_recency_days"] = (as_of - product["product_last_date"]).dt.days.clip(lower=0)
    recent_product = (
        history.loc[history["InvoiceDate"] >= as_of - pd.Timedelta(days=90)]
        .groupby("StockCode", sort=False)
        .agg(product_quantity_90d=("Quantity", "sum"))
    )
    product = product.join(recent_product)

    customer_product = history.groupby(["CustomerID", "StockCode"], sort=False).agg(
        customer_product_quantity=("Quantity", "sum"),
        customer_product_invoice_count=("InvoiceNo", "nunique"),
        customer_product_last_date=("InvoiceDate", "max"),
        customer_product_unit_price=("UnitPrice", "mean"),
    )
    customer_product["customer_product_recency_days"] = (
        as_of - customer_product["customer_product_last_date"]
    ).dt.days.clip(lower=0)

    indexed_pairs = pairs.copy()
    indexed_pairs["pair_row"] = range(len(indexed_pairs))
    result = indexed_pairs.merge(
        customer.reset_index(),
        on="CustomerID",
        how="left",
        validate="many_to_one",
    )
    result = result.merge(
        product.reset_index(),
        on="StockCode",
        how="left",
        validate="many_to_one",
    )
    result = result.merge(
        customer_product.reset_index(),
        on=["CustomerID", "StockCode"],
        how="left",
        validate="many_to_one",
    )

    result["customer_has_purchased_before"] = (
        result["customer_product_invoice_count"].notna().astype("int8")
    )
    result["customer_product_quantity"] = result["customer_product_quantity"].fillna(0)
    result["customer_product_invoice_count"] = result["customer_product_invoice_count"].fillna(0)
    result["customer_product_recency_days"] = result["customer_product_recency_days"].fillna(3650)
    result["customer_product_unit_price"] = result["customer_product_unit_price"].fillna(
        result["product_unit_price"]
    )

    numeric_features = [column for column in FEATURE_COLUMNS if column in result.columns]
    result[numeric_features] = (
        result[numeric_features].fillna(0).replace([float("inf"), float("-inf")], 0)
    )
    return result.sort_values("pair_row").reset_index(drop=True)
