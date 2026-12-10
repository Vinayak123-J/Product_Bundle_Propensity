"""MongoDB connection manager, collection accessors, and index setup."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from bundle_propensity.config import get_settings

try:
    from pymongo import ASCENDING, DESCENDING, IndexModel, MongoClient
except ImportError:  # pragma: no cover
    ASCENDING = 1
    DESCENDING = -1
    IndexModel = None
    MongoClient = None


class MongoStore:
    """Manages MongoDB client, collections, indexes, and prediction logs."""

    def __init__(self, uri: str | None = None, database: str | None = None):
        settings = get_settings()
        self.uri = uri or settings.mongodb_uri
        self.database_name = database or settings.mongodb_database
        self.client = None
        self.db = None
        self.collection = None  # prediction_logs (kept for compatibility)
        self.prediction_logs = None
        self.bundles = None
        self.bundle_events = None
        self.chat_history = None
        self.users = None

        if MongoClient is not None:
            try:
                client = MongoClient(self.uri, serverSelectionTimeoutMS=1500)
                client.admin.command("ping")
                self.client = client
                self.db = client[self.database_name]
                self.prediction_logs = self.db["prediction_logs"]
                self.collection = self.prediction_logs
                self.bundles = self.db["bundles"]
                self.bundle_events = self.db["bundle_events"]
                self.chat_history = self.db["chat_history"]
                self.users = self.db["users"]
                self.ensure_indexes()
            except Exception:
                self.client = None
                self.db = None
                self.collection = None
                self.prediction_logs = None
                self.bundles = None
                self.bundle_events = None
                self.chat_history = None
                self.users = None

    @property
    def is_connected(self) -> bool:
        return self.db is not None

    def ensure_indexes(self) -> None:
        """Create indexes required for integrity, uniqueness, and query performance."""
        if self.db is None or IndexModel is None:
            return

        self.prediction_logs.create_indexes(
            [IndexModel([("created_at", DESCENDING)], name="idx_prediction_logs_created")]
        )
        self.users.create_indexes(
            [IndexModel([("username", ASCENDING)], unique=True, name="uq_users_username")]
        )
        self.bundles.create_indexes(
            [
                IndexModel([("bundle_id", ASCENDING)], unique=True, name="uq_bundles_bundle_id"),
                IndexModel(
                    [("bundle_signature", ASCENDING)],
                    unique=True,
                    partialFilterExpression={"status": {"$in": ["draft", "approved"]}},
                    name="uq_active_bundle_signature",
                ),
                IndexModel(
                    [("status", ASCENDING), ("updated_at", DESCENDING)],
                    name="idx_bundles_status_updated",
                ),
                IndexModel([("name", ASCENDING)], name="idx_bundles_name"),
                IndexModel([("product_codes", ASCENDING)], name="idx_bundles_product_codes"),
            ]
        )
        self.bundle_events.create_indexes(
            [
                IndexModel(
                    [("bundle_id", ASCENDING), ("timestamp", DESCENDING)],
                    name="idx_bundle_events_bundle_ts",
                ),
                IndexModel([("timestamp", DESCENDING)], name="idx_bundle_events_ts"),
            ]
        )
        self.chat_history.create_indexes(
            [
                IndexModel(
                    [("username", ASCENDING), ("session_id", ASCENDING), ("created_at", ASCENDING)],
                    name="idx_chat_user_session_ts",
                )
            ]
        )

    def log_prediction(self, payload: dict[str, Any], result: dict[str, Any]) -> Optional[str]:
        if self.prediction_logs is None:
            return None
        document = {**payload, **result, "created_at": datetime.now(timezone.utc)}
        return str(self.prediction_logs.insert_one(document).inserted_id)

    def get_history(self, limit: int = 100) -> list[dict[str, Any]]:
        if self.prediction_logs is None:
            return []
        cursor = self.prediction_logs.find({}, {"_id": 0}).sort("created_at", -1).limit(limit)
        records = list(cursor)
        for record in records:
            if isinstance(record.get("created_at"), datetime):
                record["created_at"] = record["created_at"].isoformat()
        return records
