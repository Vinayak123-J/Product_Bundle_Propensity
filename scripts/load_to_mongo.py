import json
import logging
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "src")]
from typing import Callable, cast

import pandas as pd
from pandas.util import hash_pandas_object
from pymongo.database import Database
from pymongo.errors import PyMongoError

from bundle_propensity.config import METRICS, PROCESSED, REPORTS
from src.db.store import connect, save


def load(db: Database) -> None:
    """Upsert a completed run and publish summary metadata last."""
    base = PROCESSED
    d = pd.read_parquet(base / "transactions.parquet")
    pred = pd.read_parquet(base / "predictions.parquet")
    pairs = json.loads((base / "bundles.json").read_text())
    meta = json.loads(METRICS.read_text())
    meta["sales"] = pd.read_csv(REPORTS / "monthly.csv").to_dict("records")
    row_hash = cast(Callable[..., pd.Series], hash_pandas_object)
    d["_id"] = "retail:" + row_hash(d, index=False).astype(str)
    if not d._id.is_unique:
        raise ValueError("Duplicate transaction IDs")
    for i in range(0, len(d), 10000):
        save(db.transactions, d.iloc[i : i + 10000].to_dict("records"))
        if i % 100000 == 0:
            logging.getLogger(__name__).info("%s %s", "Lines processed", i)
    db.transactions.create_index([("CustomerID", 1), ("InvoiceDate", 1)])
    customers = pred[["CustomerID", "orders", "days", "spend"]].drop_duplicates()
    customers["_id"] = "retail:" + customers.CustomerID.astype(str)
    save(db.customers, customers.to_dict("records"))
    db.customers.create_index("CustomerID")
    pred["_id"] = "retail:" + pred.bundle + ":" + pred.CustomerID.astype(str)
    save(db.predictions, pred.to_dict("records"))
    db.predictions.create_index([("bundle", 1), ("probability", -1)])
    db.predictions.create_index("CustomerID")
    save(
        db.bundles,
        [
            dict(
                p,
                _id="retail:" + p["bundle"],
                bundle_id="retail:" + p["bundle"],
                source="retail",
            )
            for p in pairs
        ],
    )
    db.bundles.create_index("source")
    db.feedback.create_index([("bundle", 1), ("created", -1)])
    db.runs.replace_one({"_id": "retail"}, meta, upsert=True)
    for name in ["transactions", "customers", "bundles", "predictions", "feedback"]:
        logging.getLogger(__name__).info("%s %s", name, db[name].count_documents({}))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    try:
        load(connect())
    except PyMongoError as exc:
        sys.exit(
            f"MongoDB load failed ({type(exc).__name__}). Check service, permissions and .env."
        )
