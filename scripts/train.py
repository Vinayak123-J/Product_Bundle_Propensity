"""Run from the repository root."""

import json
import logging
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "src")]
os.environ["OMP_NUM_THREADS"] = "4"
import joblib
import pandas as pd

from bundle_propensity.config import METADATA, METRICS, MODELS, PAIR_MODEL, PROCESSED, REPORTS
from bundle_propensity.pipeline.data.loader import load_raw_retail_data
from src.data.retail import clean
from src.features.snapshot import FEATURES, score, snapshot
from src.models.evaluation import compare
from src.recommend.pairs import mine


def run(raw: pd.DataFrame) -> None:
    """Build the fixed catalogue, time splits, model, reports and current scores."""
    for folder in [MODELS, REPORTS / "figures", PROCESSED]:
        Path(folder).mkdir(parents=True, exist_ok=True)
    d = clean(raw)
    logging.getLogger(__name__).info("%s %s", "Clean lines", len(d))
    d.to_parquet(PROCESSED / "transactions.parquet", index=False)
    monthly = d.groupby(d.InvoiceDate.dt.strftime("%Y-%m")).Revenue.sum().round(2)
    monthly.to_csv(REPORTS / "monthly.csv")
    start = pd.Timestamp("2010-10-01")
    test_at = pd.Timestamp("2011-10-10")
    live = d.InvoiceDate.max().normalize() + pd.Timedelta(days=1)
    if live < test_at + pd.Timedelta(days=60):
        raise ValueError("Incomplete test period")
    pairs = mine(d[d.InvoiceDate < start])
    logging.getLogger(__name__).info("%s %s", "Candidates", len(pairs))
    dates = pd.date_range(start, periods=6, freq="60D")
    train = pd.concat([snapshot(d, pairs, t, True) for t in dates], ignore_index=True)
    test = snapshot(d, pairs, test_at, True).sample(frac=1, random_state=42)
    model, metrics = compare(train, test)
    meta = dict(
        raw=len(raw),
        clean=len(d),
        identified=int(d.CustomerID.count()),
        invoices=d.InvoiceNo.nunique(),
        train_dates=dates.strftime("%Y-%m-%d").tolist(),
        train_rows=len(train),
        train_events=int(train.target.sum()),
        test_start=str(test_at.date()),
        test_rows=len(test),
        events=int(test.target.sum()),
        as_of=str(live.date()),
        features=FEATURES,
        model="Boosted",
        metrics=metrics,
    )
    logging.getLogger(__name__).info(json.dumps(meta, indent=2))
    METRICS.write_text(json.dumps(meta, indent=2))
    METADATA.write_text(json.dumps({k: v for k, v in meta.items() if k != "metrics"}, indent=2))
    joblib.dump(model, PAIR_MODEL, compress=3)
    price = d.groupby("StockCode").UnitPrice.median()
    names = d.groupby("StockCode").Description.last()
    pairs["price"] = pairs.a.map(price) + pairs.b.map(price)
    pairs["name"] = pairs.a.map(names) + " + " + pairs.b.map(names)
    pairs.to_json(PROCESSED / "bundles.json", orient="records", double_precision=15)
    current = score(model, snapshot(d, pairs, live))
    current.to_parquet(PROCESSED / "predictions.parquet", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monthly.plot.bar(color="#12776a", figsize=(10, 4), ylabel="Sales (GBP)", xlabel="Invoice month")
    plt.tight_layout()
    plt.savefig(REPORTS / "figures/sales.png")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run(load_raw_retail_data())
