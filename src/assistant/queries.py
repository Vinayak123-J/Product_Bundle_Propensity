"""Read-only data access. Only catalogue IDs and integer customer IDs enter filters."""

import json
import re
from typing import Any

from pymongo.database import Database

from bundle_propensity.config import METADATA, METRICS

Row = dict[str, Any]


def candidates(db: Database) -> list[Row]:
    """Read only the published pair fields needed for explanations."""
    return list(
        db.bundles.find(
            {"source": "retail"},
            {
                "_id": 0,
                "bundle": 1,
                "a": 1,
                "b": 1,
                "name": 1,
                "support": 1,
                "confidence": 1,
                "lift": 1,
            },
        )
    )


def predictions(
    db: Database, *, bundle: str | None = None, customer: int | None = None
) -> list[Row]:
    """Fetch up to five ranked targets or one customer's best pair."""
    if (bundle is None) == (customer is None):
        raise ValueError("Select one filter")
    if bundle is not None and (
        not isinstance(bundle, str)
        or not re.fullmatch(r"[0-9]{5}[A-Z]{0,2}-[0-9]{5}[A-Z]{0,2}", bundle)
    ):
        raise ValueError("Unknown pair format")
    if customer is not None and (type(customer) is not int or customer <= 0):
        raise ValueError("Invalid customer reference")
    query = {"bundle": bundle} if bundle else {"CustomerID": customer}
    query["_id"] = {"$regex": "^retail:"}
    fields = {"_id": 0, "CustomerID": 1, "bundle": 1, "probability": 1, "together": 1}
    return list(
        db.predictions.find(query, fields)
        .sort([("probability", -1), ("CustomerID", 1), ("bundle", 1)])
        .limit(5 if bundle else 1)
    )


def performance(db: Database) -> tuple[Row, list[Row]]:
    """Reject inconsistent file and database snapshots instead of mixing runs."""
    meta = json.loads(METADATA.read_text(encoding="utf8"))
    report = json.loads(METRICS.read_text(encoding="utf8"))
    run = db.runs.find_one({"_id": "retail"})
    if (
        not run
        or any(report.get(k) != v or run.get(k) != v for k, v in meta.items())
        or report["metrics"] != run["metrics"]
    ):
        raise ValueError("Run mismatch")
    return meta, [{"model": key, **values} for key, values in report["metrics"].items()]
