"""Product catalogue, customer analytics, and personalized 30-day recommendations."""

from __future__ import annotations

import pickle
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from bundle_propensity.config import get_settings
from bundle_propensity.pipeline.data.loader import load_cleaned_transactions, load_product_catalogue
from bundle_propensity.pipeline.features.product_features import FEATURE_COLUMNS, build_pair_features


@lru_cache(maxsize=1)
def load_transactions() -> pd.DataFrame:
    return load_cleaned_transactions()


@lru_cache(maxsize=1)
def load_catalogue() -> pd.DataFrame:
    return load_product_catalogue()


@lru_cache(maxsize=1)
def load_recommendation_artifact() -> dict[str, Any]:
    model_path = get_settings().recommender_model_path
    if not model_path.exists():
        raise FileNotFoundError(
            f"Product recommendation model is missing: {model_path}. "
            "Run `python -m bundle_propensity.pipeline.run_all --steps train_recommender`."
        )
    with model_path.open("rb") as file:
        artifact = pickle.load(file)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError(f"Unexpected recommendation model format: {model_path}")
    return artifact


@lru_cache(maxsize=1)
def load_association_rules() -> pd.DataFrame:
    rules_path = get_settings().association_rules_path
    if not rules_path.exists():
        return pd.DataFrame()
    return pd.read_csv(rules_path, dtype=str).fillna("")


def is_recommender_ready() -> bool:
    settings = get_settings()
    return (
        settings.recommender_model_path.exists()
        and settings.cleaned_transactions_path.exists()
        and settings.product_catalogue_path.exists()
    )


def product_page(
    search: str = "",
    sort_by: str = "popularity",
    page: int = 1,
    page_size: int = 50,
) -> dict[str, Any]:
    catalogue = load_catalogue()
    result = catalogue
    query = search.strip().casefold()
    if query:
        result = result.loc[
            result["StockCode"].str.casefold().str.contains(query, na=False)
            | result["Description"].str.casefold().str.contains(query, na=False)
        ]

    sort_column = {
        "popularity": "TotalQuantitySold",
        "revenue": "TotalRevenue",
        "price": "UnitPrice",
        "description": "Description",
    }.get(sort_by)
    if sort_column is None:
        raise ValueError("sort_by must be popularity, revenue, price, or description.")

    result = result.sort_values(
        sort_column,
        ascending=(sort_by == "description"),
        na_position="last",
    )
    total = len(result)
    start = (page - 1) * page_size
    items = result.iloc[start : start + page_size].astype(object)
    items = items.where(pd.notna(items), None)
    return {
        "total_products": int(len(catalogue)),
        "filtered_products": int(total),
        "page": page,
        "page_size": page_size,
        "total_pages": int(np.ceil(total / page_size)) if total else 0,
        "products": items.to_dict(orient="records"),
    }


def customer_ids(search: str = "", limit: int = 100) -> list[int]:
    customers = load_transactions()["CustomerID"].drop_duplicates().sort_values()
    query = search.strip()
    if query:
        customers = customers.loc[customers.astype(str).str.contains(query, regex=False)]
    return customers.head(limit).astype(int).tolist()


def get_customer_transactions(customer_id: int) -> pd.DataFrame:
    transactions = load_transactions()
    return transactions.loc[transactions["CustomerID"].eq(customer_id)].sort_values(
        ["InvoiceDate", "InvoiceNo"], ascending=[False, False]
    )


def customer_analytics(customer_id: int) -> dict[str, Any] | None:
    rows = get_customer_transactions(customer_id)
    if rows.empty:
        return None

    invoice = rows.groupby("InvoiceNo", sort=False).agg(
        InvoiceDate=("InvoiceDate", "min"),
        InvoiceValue=("Revenue", "sum"),
    )
    first = rows["InvoiceDate"].min()
    last = rows["InvoiceDate"].max()
    active_days = max((last.normalize() - first.normalize()).days, 1)
    by_product = (
        rows.groupby(["StockCode", "Description"], dropna=False)
        .agg(
            Quantity=("Quantity", "sum"),
            Invoices=("InvoiceNo", "nunique"),
            Spend=("Revenue", "sum"),
        )
        .reset_index()
        .sort_values(["Quantity", "Spend"], ascending=False)
    )
    repeat_products = by_product.loc[by_product["Invoices"] > 1]
    monthly = (
        rows.assign(Month=rows["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby("Month")["Revenue"]
        .sum()
        .sort_index()
    )
    timeline = invoice.sort_values("InvoiceDate")

    return {
        "customer_id": customer_id,
        "total_orders": int(invoice.shape[0]),
        "total_spending": float(rows["Revenue"].sum()),
        "average_order_value": float(invoice["InvoiceValue"].mean()),
        "total_products_purchased": int(rows["Quantity"].sum()),
        "unique_products": int(rows["StockCode"].nunique()),
        "last_purchase_date": last.isoformat(),
        "first_purchase_date": first.isoformat(),
        "purchase_frequency_per_30_days": float(invoice.shape[0] * 30 / active_days),
        "repeat_purchase_products": int(len(repeat_products)),
        "repeat_purchase_invoices": int(repeat_products["Invoices"].sum()),
        "timeline": [
            {
                "invoice_date": date.isoformat(),
                "invoice_count": int(group.shape[0]),
                "spend": float(group["InvoiceValue"].sum()),
            }
            for date, group in timeline.groupby(timeline["InvoiceDate"].dt.date)
        ],
        "monthly_spending": [
            {"month": str(month), "spending": float(amount)}
            for month, amount in monthly.items()
        ],
        "top_products": [
            {
                "stock_code": str(row.StockCode),
                "description": str(row.Description),
                "quantity": int(row.Quantity),
                "invoice_count": int(row.Invoices),
                "spend": float(row.Spend),
                "is_repeat_purchase": bool(row.Invoices > 1),
            }
            for row in by_product.head(20).itertuples(index=False)
        ],
    }


def customer_history_page(
    customer_id: int,
    page: int = 1,
    page_size: int = 100,
) -> dict[str, Any] | None:
    rows = get_customer_transactions(customer_id)
    if rows.empty:
        return None
    total = len(rows)
    start = (page - 1) * page_size
    selected = rows.iloc[start : start + page_size].copy()
    selected["InvoiceDate"] = selected["InvoiceDate"].map(
        lambda value: value.isoformat() if pd.notna(value) else None
    )
    selected = selected.rename(
        columns={
            "InvoiceNo": "invoice_number",
            "InvoiceDate": "invoice_date",
            "Description": "product_name",
            "StockCode": "stock_code",
            "Quantity": "quantity",
            "UnitPrice": "unit_price",
            "Revenue": "transaction_value",
        }
    )
    columns = [
        "invoice_number",
        "invoice_date",
        "product_name",
        "stock_code",
        "quantity",
        "unit_price",
        "transaction_value",
    ]
    return {
        "customer_id": customer_id,
        "total_transactions": int(total),
        "page": page,
        "page_size": page_size,
        "total_pages": int(np.ceil(total / page_size)),
        "transactions": selected[columns].to_dict(orient="records"),
    }


def _rule_explanation(stock_code: str, prior_products: set[str]) -> str | None:
    rules = load_association_rules()
    required = {"antecedents", "consequents", "confidence", "lift"}
    if rules.empty or not required.issubset(rules.columns):
        return None
    matches = []
    for row in rules.itertuples(index=False):
        antecedents = set(str(row.antecedents).split(", "))
        consequents = set(str(row.consequents).split(", "))
        if antecedents and antecedents.issubset(prior_products) and stock_code in consequents:
            try:
                matches.append((float(row.confidence), float(row.lift), antecedents))
            except (TypeError, ValueError):
                continue
    if not matches:
        return None
    confidence, lift, antecedents = max(matches, key=lambda match: (match[0], match[1]))
    catalogue = load_catalogue().set_index("StockCode")
    descriptions = [
        str(catalogue.loc[code, "Description"])
        for code in antecedents
        if code in catalogue.index
    ]
    antecedent_name = ", ".join(descriptions) if descriptions else "items in this customer's history"
    return (
        f"Historical baskets often pair this with {antecedent_name} "
        f"(association-rule confidence {confidence:.1%}, lift {lift:.2f})."
    )


def personalized_recommendations(
    customer_id: int,
    top_n: int = 10,
) -> dict[str, Any] | None:
    customer_rows = get_customer_transactions(customer_id)
    if customer_rows.empty:
        return None

    invoice_count = int(customer_rows["InvoiceNo"].nunique())
    if invoice_count < 2:
        latest_date = load_transactions()["InvoiceDate"].max().normalize()
        return {
            "customer_id": customer_id,
            "status": "insufficient_history",
            "message": (
                "At least two historical invoices are needed for customer-specific "
                "recommendations. This customer currently has fewer than two."
            ),
            "history_invoice_count": invoice_count,
            "forecast_horizon_days": 30,
            "forecast_start": str((latest_date + pd.Timedelta(days=1)).date()),
            "data_through": str(latest_date.date()),
            "new_product_recommendations": [],
            "repeat_purchase_predictions": [],
        }

    artifact = load_recommendation_artifact()
    all_transactions = load_transactions()
    as_of = all_transactions["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    history = all_transactions.loc[all_transactions["InvoiceDate"] < as_of]
    candidate_codes = [str(code) for code in artifact["eligible_stock_codes"]]
    catalogue = load_catalogue()
    candidate_catalogue = catalogue.loc[
        catalogue["StockCode"].astype(str).isin(candidate_codes)
        & catalogue["NumberOfInvoices"].ge(int(artifact.get("min_product_invoice_count", 5)))
    ].copy()
    if candidate_catalogue.empty:
        return {
            "customer_id": customer_id,
            "status": "no_eligible_products",
            "message": "No products meet the model's minimum historical transaction support.",
            "history_invoice_count": invoice_count,
            "forecast_horizon_days": 30,
            "forecast_start": str(as_of.date()),
            "data_through": str((as_of - pd.Timedelta(days=1)).date()),
            "new_product_recommendations": [],
            "repeat_purchase_predictions": [],
        }

    pair_rows = pd.DataFrame(
        {
            "CustomerID": customer_id,
            "StockCode": candidate_catalogue["StockCode"].astype(str).to_numpy(),
        }
    )
    features = build_pair_features(history, pair_rows, as_of)
    classifier = artifact["model"]
    feature_columns = artifact.get("feature_columns", FEATURE_COLUMNS)
    probabilities = classifier.predict_proba(features[feature_columns])[:, 1]
    candidate_catalogue = candidate_catalogue.reset_index(drop=True)
    candidate_catalogue["propensity_score"] = probabilities

    prior_products = set(customer_rows["StockCode"].astype(str))
    product_invoice_counts = customer_rows.groupby("StockCode")["InvoiceNo"].nunique().to_dict()

    def format_products(frame: pd.DataFrame, recommendation_type: str) -> list[dict[str, Any]]:
        output = []
        for row in frame.head(top_n).itertuples(index=False):
            code = str(row.StockCode)
            support = _rule_explanation(code, prior_products)
            if recommendation_type == "repeat":
                count = int(product_invoice_counts.get(code, 0))
                explanation = (
                    f"Previously purchased on {count} invoices; the model combines "
                    "customer repeat history, product popularity, price and recency."
                )
            elif support:
                explanation = (
                    f"The model ranks this product using customer and product history. {support}"
                )
            else:
                explanation = (
                    "The model ranks this using customer purchase patterns, product "
                    "popularity, price and recency; no direct co-purchase rule was found."
                )
            output.append(
                {
                    "stock_code": code,
                    "product_name": str(row.Description),
                    "unit_price": float(row.UnitPrice),
                    "propensity_score": float(row.propensity_score),
                    "propensity_percentage": f"{float(row.propensity_score) * 100:.2f}%",
                    "recommendation_explanation": explanation,
                    "recommendation_type": recommendation_type,
                }
            )
        return output

    repeat_mask = candidate_catalogue["StockCode"].astype(str).isin(prior_products)
    new_products = candidate_catalogue.loc[~repeat_mask].sort_values(
        "propensity_score", ascending=False
    )
    repeat_products = candidate_catalogue.loc[repeat_mask].sort_values(
        "propensity_score", ascending=False
    )
    return {
        "customer_id": customer_id,
        "status": "ready",
        "forecast_horizon_days": int(artifact.get("forecast_horizon_days", 30)),
        "forecast_start": str(as_of.date()),
        "data_through": str((as_of - pd.Timedelta(days=1)).date()),
        "history_invoice_count": invoice_count,
        "eligible_product_count": int(len(candidate_catalogue)),
        "excluded_product_count": int(len(catalogue) - len(candidate_catalogue)),
        "minimum_product_invoice_support": int(artifact.get("min_product_invoice_count", 5)),
        "model": type(classifier).__name__,
        "new_product_recommendations": format_products(new_products, "new"),
        "repeat_purchase_predictions": format_products(repeat_products, "repeat"),
    }
