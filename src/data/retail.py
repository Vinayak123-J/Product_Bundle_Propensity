import numpy as np
import pandas as pd


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize retail lines while retaining anonymous sales for discovery."""
    d = raw.rename(
        columns={
            "Invoice": "InvoiceNo",
            "Price": "UnitPrice",
            "Customer ID": "CustomerID",
        }
    ).copy()
    required = "InvoiceNo StockCode Quantity UnitPrice CustomerID InvoiceDate".split()
    missing = set(required) - set(d)
    if missing:
        raise ValueError("Missing columns " + ", ".join(sorted(missing)))
    for key in ["InvoiceNo", "StockCode"]:
        d[key] = (
            d[key].astype("string").str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
        )
    for key in ["Quantity", "UnitPrice", "CustomerID"]:
        d[key] = pd.to_numeric(d[key], errors="coerce").replace([np.inf, -np.inf], np.nan)
    d["InvoiceDate"] = pd.to_datetime(d.InvoiceDate, errors="coerce")
    d["CustomerID"] = d.CustomerID.where((d.CustomerID > 0) & (d.CustomerID % 1 == 0)).astype(
        "Int64"
    )
    d = (
        d.loc[
            d.InvoiceNo.str.len().gt(0)
            & ~d.InvoiceNo.str.startswith("C")
            & d.StockCode.str.fullmatch("[0-9]{5}[A-Z]{0,2}")
            & d.InvoiceDate.notna()
            & d.Quantity.gt(0)
            & d.UnitPrice.gt(0)
        ]
        .drop_duplicates()
        .copy()
    )
    d["Revenue"] = d.Quantity * d.UnitPrice
    if d.empty or not np.isfinite(d.Revenue).all():
        raise ValueError("No usable sales or invalid revenue")
    return d
