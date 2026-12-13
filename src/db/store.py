"""Shared MongoDB connection and idempotent batch writes."""

from collections.abc import Iterable
from itertools import islice

from pymongo import MongoClient, ReplaceOne
from pymongo.collection import Collection
from pymongo.database import Database

from bundle_propensity.config import get_settings


def connect() -> Database:
    """Return the configured database after a successful ping."""
    settings = get_settings()
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=2200)
    client.admin.command("ping")
    return client[settings.mongodb_database]


def save(collection: Collection, records: Iterable[dict]) -> None:
    """Upsert bounded batches using deterministic document keys."""
    records = iter(records)
    while batch := list(islice(records, 2000)):
        if any(not r.get("_id") and r.get("_id") != 0 for r in batch):
            raise ValueError("Every record needs a stable ID")
        collection.bulk_write(
            [ReplaceOne({"_id": r["_id"]}, r, upsert=True) for r in batch], ordered=False
        )
