"""Shared dataset loading utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bundle_propensity.config import get_settings


def load_raw_retail_data(
    raw_path: Path | None = None,
    *,
    usecols: list[str] | None = None,
    dtype: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load and standardize column names from the Online Retail II Excel workbook."""
    path = raw_path or get_settings().raw_retail_path
    if not path.exists():
        raise FileNotFoundError(f"Raw Online Retail II workbook not found: {path}")

    excel = pd.ExcelFile(path)
    frames = [
        pd.read_excel(excel, sheet_name=sheet, usecols=usecols, dtype=dtype)
        for sheet in excel.sheet_names
    ]
    df = pd.concat(frames, ignore_index=True)
    df.columns = df.columns.str.strip()
    return df.rename(
        columns={
            "Invoice": "InvoiceNo",
            "Price": "UnitPrice",
            "Customer ID": "CustomerID",
        }
    )


def load_cleaned_transactions(path: Path | None = None) -> pd.DataFrame:
    """Load cleaned transaction records with consistent types."""
    csv_path = path or get_settings().cleaned_transactions_path
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cleaned transaction data is missing: {csv_path}. "
            "Run `python -m bundle_propensity.pipelines.run_all --steps cleanse`."
        )

    df = pd.read_csv(
        csv_path,
        dtype={"InvoiceNo": "string", "StockCode": "string"},
        parse_dates=["InvoiceDate"],
    )
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")
    df = df.dropna(subset=["InvoiceNo", "StockCode", "InvoiceDate", "CustomerID"])
    df["CustomerID"] = df["CustomerID"].astype("int64")
    df["InvoiceNo"] = df["InvoiceNo"].str.strip()
    df["StockCode"] = df["StockCode"].str.strip()
    if "Revenue" not in df.columns:
        df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    return df


def load_product_catalogue(path: Path | None = None) -> pd.DataFrame:
    """Load the generated product catalogue CSV."""
    csv_path = path or get_settings().product_catalogue_path
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Product catalogue is missing: {csv_path}. "
            "Run `python -m bundle_propensity.pipelines.run_all --steps catalogue`."
        )
    return pd.read_csv(csv_path, dtype={"StockCode": "string"})


def load_customer_features(path: Path | None = None) -> pd.DataFrame:
    """Load customer-level bundle propensity features."""
    csv_path = path or get_settings().customer_features_path
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Customer features dataset is missing: {csv_path}. "
            "Run `python -m bundle_propensity.pipelines.run_all --steps customer_features`."
        )
    return pd.read_csv(csv_path)
