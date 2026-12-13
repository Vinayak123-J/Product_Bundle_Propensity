"""Exploratory data analysis report generation."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from bundle_propensity.config import get_settings
from bundle_propensity.pipeline.data.loader import load_raw_retail_data


def run_eda(raw_path: Path | None = None, report_path: Path | None = None) -> dict:
    """Compute dataset quality and revenue diagnostics on the raw retail workbook."""
    settings = get_settings()
    target_path = report_path or settings.eda_report_path
    df = load_raw_retail_data(raw_path)

    quantity = pd.to_numeric(df.get("Quantity"), errors="coerce")
    price = pd.to_numeric(df.get("UnitPrice"), errors="coerce")
    invoice = df.get("InvoiceNo").astype("string")
    country = df.get("Country")

    report = {
        "shape": list(df.shape),
        "dtypes": {key: str(value) for key, value in df.dtypes.items()},
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_records": int(df.duplicated().sum()),
        "unique_customers": int(df["CustomerID"].nunique(dropna=True)),
        "unique_invoices": int(invoice.nunique(dropna=True)),
        "negative_or_zero_quantity_records": int((quantity <= 0).sum()),
        "invalid_price_records": int((price <= 0).sum()),
        "cancelled_invoice_records": int(invoice.str.startswith("C", na=False).sum()),
        "top_selling_products": (
            df.assign(Quantity=quantity)
            .loc[lambda frame: frame["Quantity"] > 0]
            .groupby("StockCode")["Quantity"]
            .sum()
            .nlargest(20)
            .to_dict()
        ),
        "country_wise_sales": (
            df.assign(Revenue=quantity * price)
            .groupby(country)["Revenue"]
            .sum()
            .nlargest(20)
            .to_dict()
        ),
    }

    target_path.parent.mkdir(parents=True, exist_ok=True)
    pd.Series(report).to_json(target_path)
    logging.getLogger(__name__).info("%s %s", "EDA report:", target_path)
    logging.getLogger(__name__).info("%s %s", "Dataset dimensions:", report["shape"])
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_eda()
