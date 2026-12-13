"""Product catalogue generation from source StockCodes and cleansed sales."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from bundle_propensity.config import get_settings
from bundle_propensity.pipeline.data.loader import load_cleaned_transactions, load_raw_retail_data


def build_product_catalogue(
    raw_path: Path | None = None,
    cleaned_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Build complete product catalogue retaining all source StockCodes."""
    settings = get_settings()
    target_path = output_path or settings.product_catalogue_path

    raw_descriptions = load_raw_retail_data(
        raw_path,
        usecols=["StockCode", "Description"],
        dtype={"StockCode": "string"},
    )
    raw_descriptions["StockCode"] = raw_descriptions["StockCode"].str.strip()
    raw_descriptions["Description"] = raw_descriptions["Description"].astype("string").str.strip()
    raw_descriptions = raw_descriptions.dropna(subset=["StockCode"])

    product_descriptions = (
        raw_descriptions.groupby("StockCode")["Description"]
        .agg(lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown")
        .rename("Description")
    )

    transactions = load_cleaned_transactions(cleaned_path).sort_values("InvoiceDate")
    sales = transactions.groupby("StockCode", sort=False).agg(
        UnitPrice=("UnitPrice", "last"),
        TotalQuantitySold=("Quantity", "sum"),
        NumberOfInvoices=("InvoiceNo", "nunique"),
        NumberOfUniqueCustomers=("CustomerID", "nunique"),
        TotalRevenue=("Revenue", "sum"),
    )

    catalogue = product_descriptions.to_frame().join(sales, how="left").reset_index()
    catalogue["TotalQuantitySold"] = catalogue["TotalQuantitySold"].fillna(0).astype("int64")
    catalogue["NumberOfInvoices"] = catalogue["NumberOfInvoices"].fillna(0).astype("int64")
    catalogue["NumberOfUniqueCustomers"] = (
        catalogue["NumberOfUniqueCustomers"].fillna(0).astype("int64")
    )
    catalogue["TotalRevenue"] = catalogue["TotalRevenue"].fillna(0.0)
    catalogue = catalogue.sort_values(["TotalQuantitySold", "TotalRevenue"], ascending=False)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    catalogue.to_csv(target_path, index=False)

    logging.getLogger(__name__).info(f"Raw unique StockCodes: {len(product_descriptions):,}")
    logging.getLogger(__name__).info(f"Catalogue rows written: {len(catalogue):,}")
    logging.getLogger(__name__).info(
        f"Products with valid sales: {int(catalogue['NumberOfInvoices'].gt(0).sum()):,}"
    )
    logging.getLogger(__name__).info(f"Saved product catalogue: {target_path}")
    return catalogue
