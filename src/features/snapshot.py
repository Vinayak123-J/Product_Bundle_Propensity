from typing import Protocol

import numpy as np
import pandas as pd


class ProbabilisticModel(Protocol):
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


FEATURES = "days orders spend count_a count_b together support confidence lift".split()


def snapshot(
    data: pd.DataFrame, pairs: pd.DataFrame, at: pd.Timestamp, labels: bool = False
) -> pd.DataFrame:
    """Compute strictly historical features and optional future pair labels."""
    h = data.loc[(data.InvoiceDate < at) & data.CustomerID.notna()]
    if h.empty:
        raise ValueError("Include identified purchases before the scoring date")
    r = h.groupby("CustomerID").agg(
        last=("InvoiceDate", "max"),
        orders=("InvoiceNo", "nunique"),
        spend=("Revenue", "sum"),
    )
    r["days"] = (at - r.pop("last")).dt.days
    codes = set(pairs.a) | set(pairs.b)

    def purchases(frame):
        f = frame.loc[frame.StockCode.isin(codes)]
        return {k: set(zip(v.CustomerID, v.InvoiceNo)) for k, v in f.groupby("StockCode")}

    past = purchases(h)
    if labels:
        future = purchases(
            data.loc[
                (data.InvoiceDate >= at)
                & (data.InvoiceDate < at + pd.Timedelta(days=60))
                & data.CustomerID.notna()
            ]
        )
    parts = []
    for p in pairs.itertuples():
        a, b = past.get(p.a, set()), past.get(p.b, set())
        frame = r.assign(bundle=p.bundle, support=p.support, confidence=p.confidence, lift=p.lift)
        for col, items in [("count_a", a), ("count_b", b), ("together", a & b)]:
            frame[col] = (
                pd.Series([c for c, _ in items], dtype="int64")
                .value_counts()
                .reindex(r.index, fill_value=0)
            )
        if labels:
            both = future.get(p.a, set()) & future.get(p.b, set())
            frame["target"] = frame.index.isin([c for c, _ in both]).astype(int)
        parts.append(frame.reset_index())
    return pd.concat(parts, ignore_index=True)


def score(model: ProbabilisticModel, frame: pd.DataFrame) -> pd.DataFrame:
    """Rank customer–pair rows by positive-class probability."""
    return frame.assign(probability=model.predict_proba(frame[FEATURES])[:, 1]).sort_values(
        "probability", ascending=False
    )
