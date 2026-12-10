"""MongoDB persistence repository for prediction logs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from bundle_propensity.config import get_settings

try:
    from pymongo import MongoClient
except ImportError:
    MongoClient = None


class MongoStore:
    """Optional MongoDB store for persisting and querying propensity predictions."""

    def __init__(self, uri: str | None = None, database: str | None = None):
        settings = get_settings()
        self.uri = uri or settings.mongodb_uri
        self.database = database or settings.mongodb_database
        self.collection = None
        if MongoClient is not None:
            try:
                client = MongoClient(self.uri, serverSelectionTimeoutMS=1200)
                client.admin.command("ping")
                self.collection = client[self.database]["prediction_logs"]
            except Exception:
                self.collection = None

    @property
    def is_connected(self) -> bool:
        return self.collection is not None

    def log_prediction(self, payload: dict, result: dict) -> Optional[str]:
        if self.collection is None:
            return None
        document = {**payload, **result, "created_at": datetime.now(timezone.utc)}
        return str(self.collection.insert_one(document).inserted_id)

    def get_history(self, limit: int = 100) -> list[dict]:
        if self.collection is None:
            return []
        cursor = self.collection.find({}, {"_id": 0}).sort("created_at", -1).limit(limit)
        records = list(cursor)
        for record in records:
            if isinstance(record.get("created_at"), datetime):
                record["created_at"] = record["created_at"].isoformat()
        return records
