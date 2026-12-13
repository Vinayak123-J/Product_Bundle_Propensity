"""Transaction data cleansing pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from bundle_propensity.config import get_settings
from bundle_propensity.pipeline.data.loader import load_raw_retail_data


def clean_retail_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply validation, deduplication, and revenue calculation to raw retail rows."""
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip()
    cleaned = cleaned.rename(
        columns={
            "Invoice": "InvoiceNo",
            "Price": "UnitPrice",
            "Customer ID": "CustomerID",
        }
    )

    cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype("string").str.strip()
    cleaned["StockCode"] = cleaned["StockCode"].astype("string").str.strip()
    cleaned["Description"] = cleaned["Description"].fillna("Unknown")
    cleaned["Quantity"] = pd.to_numeric(cleaned["Quantity"], errors="coerce")
    cleaned["UnitPrice"] = pd.to_numeric(cleaned["UnitPrice"], errors="coerce")
    cleaned["CustomerID"] = pd.to_numeric(cleaned["CustomerID"], errors="coerce")
    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"], errors="coerce")

    valid_mask = (
        cleaned["InvoiceNo"].notna()
        & cleaned["StockCode"].notna()
        & cleaned["CustomerID"].notna()
        & cleaned["InvoiceDate"].notna()
        & (cleaned["Quantity"] > 0)
        & (cleaned["UnitPrice"] > 0)
        & ~cleaned["InvoiceNo"].str.startswith("C", na=False)
    )
    result = cleaned.loc[valid_mask].drop_duplicates().copy()
    result["CustomerID"] = result["CustomerID"].astype("int64")
    result["Revenue"] = result["Quantity"] * result["UnitPrice"]
    return result.replace([np.inf, -np.inf], np.nan)


def cleanse_transactions(
    raw_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Read raw Online Retail II workbook, cleanse transactions, and save interim CSV."""
    settings = get_settings()
    target_path = output_path or settings.cleaned_transactions_path
    raw_df = load_raw_retail_data(raw_path)
    cleaned = clean_retail_dataframe(raw_df)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(target_path, index=False)

    logging.getLogger(__name__).info(f"Original rows: {len(raw_df):,}")
    logging.getLogger(__name__).info(f"Cleaned rows: {len(cleaned):,}")
    logging.getLogger(__name__).info(f"Removed rows: {len(raw_df) - len(cleaned):,}")
    logging.getLogger(__name__).info(f"Saved cleaned dataset: {target_path}")
    return cleaned
