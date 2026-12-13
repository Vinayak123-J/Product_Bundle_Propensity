"""Validated MongoDB repositories for users, bundles, audit events, and chat history."""

from __future__ import annotations

import math
import re
import uuid
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from pymongo import ASCENDING, DESCENDING
from pymongo.errors import DuplicateKeyError

from bundle_propensity.db.mongo_store import MongoStore
from bundle_propensity.db.security import hash_password, verify_password

VALID_ROLES = {"admin", "viewer"}
VALID_BUNDLE_STATUSES = {"draft", "approved", "archived"}
VALID_CHAT_ROLES = {"user", "assistant"}


class DatabaseError(Exception):
    """Base exception for database operations."""


class DatabaseUnavailableError(DatabaseError):
    """Raised when MongoDB is not connected."""


class ValidationError(DatabaseError):
    """Raised when document input fails validation."""


class DuplicateBundleError(DatabaseError):
    """Raised when an active bundle with the same product set already exists."""


class DuplicateUserError(DatabaseError):
    """Raised when attempting to create a user whose username already exists."""


class BundleNotFoundError(DatabaseError):
    """Raised when a requested bundle_id does not exist."""


class UserNotFoundError(DatabaseError):
    """Raised when a requested username does not exist."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _serialize_doc(doc: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in doc.items():
        if key == "_id":
            continue
        if isinstance(value, datetime):
            out[key] = value.isoformat()
        else:
            out[key] = value
    return out


def compute_bundle_signature(product_codes: list[str]) -> str:
    """Return canonical sorted signature for duplicate-bundle detection."""
    cleaned = [str(code).strip() for code in product_codes if str(code).strip()]
    unique_codes = sorted(set(cleaned))
    if len(unique_codes) < 2:
        raise ValidationError("A bundle must contain at least two distinct product codes.")
    return "|".join(unique_codes)


def _validate_evidence(evidence: dict[str, Any] | None) -> dict[str, Any]:
    if evidence is None:
        return {}
    if not isinstance(evidence, dict):
        raise ValidationError("evidence must be an object.")
    cleaned: dict[str, Any] = {}
    for key in ("support", "confidence", "lift", "model_score", "propensity_score"):
        if key in evidence and evidence[key] is not None:
            try:
                val = float(evidence[key])
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"evidence.{key} must be numeric.") from exc
            if math.isnan(val) or math.isinf(val):
                raise ValidationError(f"evidence.{key} must be finite.")
            cleaned[key] = val
    for key, value in evidence.items():
        if key not in cleaned:
            cleaned[key] = value
    return cleaned


def _validate_discount(discount_pct: float) -> float:
    try:
        value = float(discount_pct)
    except (TypeError, ValueError) as exc:
        raise ValidationError("discount_pct must be numeric.") from exc
    if math.isnan(value) or math.isinf(value) or not (0.0 <= value <= 100.0):
        raise ValidationError("discount_pct must be between 0 and 100.")
    return round(value, 2)


def _compute_discounted_price(bundle_price: float, discount_pct: float) -> float:
    price = Decimal(str(bundle_price))
    discount = Decimal(str(discount_pct))
    discounted = price * (Decimal("1") - discount / Decimal("100"))
    return float(discounted.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _validate_price(price: float) -> float:
    try:
        value = float(price)
    except (TypeError, ValueError) as exc:
        raise ValidationError("bundle_price must be numeric.") from exc
    if math.isnan(value) or math.isinf(value) or value < 0.0:
        raise ValidationError("bundle_price must be non-negative.")
    return round(value, 2)


class UserRepository:
    """CRUD and authentication operations for dashboard/API users."""

    def __init__(self, store: MongoStore):
        self.store = store

    def _require_collection(self):
        if self.store.users is None:
            raise DatabaseUnavailableError("MongoDB is unavailable.")
        return self.store.users

    def create_user(self, username: str, password: str, role: str = "viewer") -> dict[str, Any]:
        users = self._require_collection()
        clean_username = str(username).strip().lower()
        if not re.fullmatch(r"[a-z0-9_.-]{3,50}", clean_username):
            raise ValidationError(
                "Username must be 3-50 characters using letters, numbers, '_', '.', or '-'."
            )
        clean_role = str(role).strip().lower()
        if clean_role not in VALID_ROLES:
            raise ValidationError(f"Role must be one of: {sorted(VALID_ROLES)}")

        try:
            password_hash = hash_password(password)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

        now = _utc_now()
        doc = {
            "username": clean_username,
            "password_hash": password_hash,
            "role": clean_role,
            "is_active": True,
            "created_at": now,
            "updated_at": now,
        }
        try:
            users.insert_one(doc)
        except DuplicateKeyError as exc:
            raise DuplicateUserError(f"User '{clean_username}' already exists.") from exc
        return self._sanitize_user(doc)

    def authenticate(self, username: str, password: str) -> dict[str, Any] | None:
        users = self._require_collection()
        clean_username = str(username).strip().lower()
        doc = users.find_one({"username": clean_username})
        if not doc or not doc.get("is_active", True):
            return None
        if not verify_password(password, doc.get("password_hash", "")):
            return None
        return self._sanitize_user(doc)

    def get_user(self, username: str) -> dict[str, Any] | None:
        users = self._require_collection()
        doc = users.find_one({"username": str(username).strip().lower()})
        return self._sanitize_user(doc) if doc else None

    def list_users(self) -> list[dict[str, Any]]:
        users = self._require_collection()
        return [self._sanitize_user(doc) for doc in users.find({}).sort("username", ASCENDING)]

    @staticmethod
    def _sanitize_user(doc: dict[str, Any]) -> dict[str, Any]:
        sanitized = _serialize_doc(doc)
        sanitized.pop("password_hash", None)
        return sanitized


class BundleRepository:
    """CRUD, lifecycle transitions, duplicate prevention, and audit events for bundles."""

    def __init__(self, store: MongoStore):
        self.store = store

    def _require_collections(self):
        if self.store.bundles is None or self.store.bundle_events is None:
            raise DatabaseUnavailableError("MongoDB is unavailable.")
        return self.store.bundles, self.store.bundle_events

    def _record_event(
        self,
        *,
        bundle_id: str,
        action: str,
        actor: str,
        changes: dict[str, Any],
    ) -> dict[str, Any]:
        _, events = self._require_collections()
        event_doc = {
            "event_id": uuid.uuid4().hex,
            "bundle_id": bundle_id,
            "action": action,
            "actor": str(actor).strip() or "system",
            "changes": changes,
            "timestamp": _utc_now(),
        }
        events.insert_one(event_doc)
        return _serialize_doc(event_doc)

    def create_bundle(
        self,
        *,
        name: str,
        product_codes: list[str],
        product_names: list[str],
        description: str,
        evidence: dict[str, Any] | None,
        discount_pct: float = 0.0,
        bundle_price: float = 0.0,
        status: str = "draft",
        actor: str = "system",
    ) -> dict[str, Any]:
        bundles, _ = self._require_collections()
        clean_name = str(name).strip()
        if len(clean_name) < 3 or len(clean_name) > 120:
            raise ValidationError("Bundle name must be between 3 and 120 characters.")

        clean_codes = [str(c).strip() for c in product_codes if str(c).strip()]
        clean_names = [str(n).strip() for n in product_names if str(n).strip()]
        if len(clean_codes) != len(clean_names):
            raise ValidationError("product_codes and product_names must have matching lengths.")
        if len(set(clean_codes)) != len(clean_codes):
            raise ValidationError("product_codes must not contain duplicates.")

        signature = compute_bundle_signature(clean_codes)
        clean_status = str(status).strip().lower()
        if clean_status not in VALID_BUNDLE_STATUSES:
            raise ValidationError(f"Status must be one of: {sorted(VALID_BUNDLE_STATUSES)}")

        clean_discount = _validate_discount(discount_pct)
        clean_price = _validate_price(bundle_price)
        clean_evidence = _validate_evidence(evidence)
        clean_description = str(description).strip()
        if not clean_description:
            raise ValidationError("Bundle description cannot be empty.")

        if clean_status in {"draft", "approved"}:
            existing = bundles.find_one(
                {
                    "bundle_signature": signature,
                    "status": {"$in": ["draft", "approved"]},
                }
            )
            if existing is not None:
                raise DuplicateBundleError(
                    f"An active bundle ('{existing['name']}', id={existing['bundle_id']}) "
                    f"already exists for products [{', '.join(clean_codes)}]."
                )

        now = _utc_now()
        bundle_id = uuid.uuid4().hex[:12]
        doc = {
            "bundle_id": bundle_id,
            "name": clean_name,
            "product_codes": clean_codes,
            "product_names": clean_names,
            "description": clean_description,
            "evidence": clean_evidence,
            "discount_pct": clean_discount,
            "bundle_price": clean_price,
            "discounted_price": _compute_discounted_price(clean_price, clean_discount),
            "status": clean_status,
            "bundle_signature": signature,
            "created_by": str(actor).strip() or "system",
            "created_at": now,
            "updated_at": now,
        }
        try:
            bundles.insert_one(doc)
        except DuplicateKeyError as exc:
            raise DuplicateBundleError(
                f"Duplicate active bundle detected for products [{', '.join(clean_codes)}]."
            ) from exc

        self._record_event(
            bundle_id=bundle_id,
            action="created",
            actor=actor,
            changes={"status": clean_status, "name": clean_name, "discount_pct": clean_discount},
        )
        return _serialize_doc(doc)

    def get_bundle(self, bundle_id: str) -> dict[str, Any] | None:
        bundles, _ = self._require_collections()
        doc = bundles.find_one({"bundle_id": str(bundle_id).strip(), "source": {"$ne": "retail"}})
        return _serialize_doc(doc) if doc else None

    def list_bundles(
        self,
        *,
        status: str | None = None,
        search: str | None = None,
        limit: int = 100,
        skip: int = 0,
    ) -> list[dict[str, Any]]:
        bundles, _ = self._require_collections()
        query: dict[str, Any] = {"source": {"$ne": "retail"}}
        if status:
            clean_status = str(status).strip().lower()
            if clean_status not in VALID_BUNDLE_STATUSES:
                raise ValidationError(f"Status must be one of: {sorted(VALID_BUNDLE_STATUSES)}")
            query["status"] = clean_status
        if search and search.strip():
            pattern = re.escape(search.strip())
            query["$or"] = [
                {"name": {"$regex": pattern, "$options": "i"}},
                {"description": {"$regex": pattern, "$options": "i"}},
                {"product_codes": {"$regex": pattern, "$options": "i"}},
                {"product_names": {"$regex": pattern, "$options": "i"}},
            ]
        cursor = bundles.find(query).sort("updated_at", DESCENDING).skip(skip).limit(limit)
        return [_serialize_doc(doc) for doc in cursor]

    def update_bundle(
        self,
        bundle_id: str,
        *,
        actor: str,
        name: str | None = None,
        description: str | None = None,
        discount_pct: float | None = None,
        product_codes: list[str] | None = None,
        product_names: list[str] | None = None,
        bundle_price: float | None = None,
    ) -> dict[str, Any]:
        bundles, _ = self._require_collections()
        existing = bundles.find_one(
            {"bundle_id": str(bundle_id).strip(), "source": {"$ne": "retail"}}
        )
        if existing is None:
            raise BundleNotFoundError(f"Bundle '{bundle_id}' was not found.")

        updates: dict[str, Any] = {}
        changes: dict[str, Any] = {}

        if name is not None:
            clean_name = str(name).strip()
            if len(clean_name) < 3 or len(clean_name) > 120:
                raise ValidationError("Bundle name must be between 3 and 120 characters.")
            if clean_name != existing["name"]:
                updates["name"] = clean_name
                changes["name"] = {"from": existing["name"], "to": clean_name}

        if description is not None:
            clean_desc = str(description).strip()
            if not clean_desc:
                raise ValidationError("Bundle description cannot be empty.")
            if clean_desc != existing["description"]:
                updates["description"] = clean_desc
                changes["description"] = {"from": existing["description"], "to": clean_desc}

        if product_codes is not None or product_names is not None:
            if product_codes is None or product_names is None:
                raise ValidationError(
                    "Both product_codes and product_names must be provided together."
                )
            clean_codes = [str(c).strip() for c in product_codes if str(c).strip()]
            clean_names = [str(n).strip() for n in product_names if str(n).strip()]
            if len(clean_codes) != len(clean_names) or len(set(clean_codes)) != len(clean_codes):
                raise ValidationError(
                    "product_codes and product_names must be unique and equal length."
                )
            new_sig = compute_bundle_signature(clean_codes)
            if new_sig != existing["bundle_signature"] and existing["status"] in {
                "draft",
                "approved",
            }:
                dup = bundles.find_one(
                    {
                        "bundle_id": {"$ne": existing["bundle_id"]},
                        "bundle_signature": new_sig,
                        "status": {"$in": ["draft", "approved"]},
                    }
                )
                if dup is not None:
                    raise DuplicateBundleError(
                        f"An active bundle ('{dup['name']}') already exists for those products."
                    )
            updates["product_codes"] = clean_codes
            updates["product_names"] = clean_names
            updates["bundle_signature"] = new_sig
            changes["product_codes"] = {"from": existing["product_codes"], "to": clean_codes}

        new_price = existing["bundle_price"]
        if bundle_price is not None:
            new_price = _validate_price(bundle_price)
            if new_price != existing["bundle_price"]:
                updates["bundle_price"] = new_price
                changes["bundle_price"] = {"from": existing["bundle_price"], "to": new_price}

        new_discount = existing["discount_pct"]
        if discount_pct is not None:
            new_discount = _validate_discount(discount_pct)
            if new_discount != existing["discount_pct"]:
                updates["discount_pct"] = new_discount
                changes["discount_pct"] = {"from": existing["discount_pct"], "to": new_discount}

        if "bundle_price" in updates or "discount_pct" in updates:
            updates["discounted_price"] = _compute_discounted_price(new_price, new_discount)

        if not updates:
            return _serialize_doc(existing)

        updates["updated_at"] = _utc_now()
        try:
            bundles.update_one({"bundle_id": existing["bundle_id"]}, {"$set": updates})
        except DuplicateKeyError as exc:
            raise DuplicateBundleError("Update conflicts with an existing active bundle.") from exc

        self._record_event(
            bundle_id=existing["bundle_id"],
            action="updated",
            actor=actor,
            changes=changes,
        )
        updated = bundles.find_one({"bundle_id": existing["bundle_id"]})
        return _serialize_doc(updated)

    def set_status(self, bundle_id: str, *, new_status: str, actor: str) -> dict[str, Any]:
        bundles, _ = self._require_collections()
        clean_status = str(new_status).strip().lower()
        if clean_status not in VALID_BUNDLE_STATUSES:
            raise ValidationError(f"Status must be one of: {sorted(VALID_BUNDLE_STATUSES)}")

        existing = bundles.find_one(
            {"bundle_id": str(bundle_id).strip(), "source": {"$ne": "retail"}}
        )
        if existing is None:
            raise BundleNotFoundError(f"Bundle '{bundle_id}' was not found.")

        old_status = existing["status"]
        if old_status == clean_status:
            return _serialize_doc(existing)

        if clean_status in {"draft", "approved"} and old_status == "archived":
            dup = bundles.find_one(
                {
                    "bundle_id": {"$ne": existing["bundle_id"]},
                    "bundle_signature": existing["bundle_signature"],
                    "status": {"$in": ["draft", "approved"]},
                }
            )
            if dup is not None:
                raise DuplicateBundleError(
                    f"Cannot restore: active bundle '{dup['name']}' already uses those products."
                )

        bundles.update_one(
            {"bundle_id": existing["bundle_id"]},
            {"$set": {"status": clean_status, "updated_at": _utc_now()}},
        )
        action = (
            "approved"
            if clean_status == "approved"
            else "archived"
            if clean_status == "archived"
            else "status_changed"
        )
        self._record_event(
            bundle_id=existing["bundle_id"],
            action=action,
            actor=actor,
            changes={"status": {"from": old_status, "to": clean_status}},
        )
        updated = bundles.find_one({"bundle_id": existing["bundle_id"]})
        return _serialize_doc(updated)

    def get_events(self, bundle_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        _, events = self._require_collections()
        query = (
            {"bundle_id": str(bundle_id).strip(), "source": {"$ne": "retail"}} if bundle_id else {}
        )
        cursor = events.find(query).sort("timestamp", DESCENDING).limit(limit)
        return [_serialize_doc(doc) for doc in cursor]


class ChatHistoryRepository:
    """Persistence for assistant conversation history per user and session."""

    def __init__(self, store: MongoStore):
        self.store = store

    def _require_collection(self):
        if self.store.chat_history is None:
            raise DatabaseUnavailableError("MongoDB is unavailable.")
        return self.store.chat_history

    def append_message(
        self,
        *,
        username: str,
        session_id: str,
        role: str,
        content: str,
        evidence_used: list[dict[str, Any]] | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        chat_history = self._require_collection()
        clean_user = str(username).strip().lower()
        clean_session = str(session_id).strip()
        clean_role = str(role).strip().lower()
        clean_content = str(content).strip()

        if not clean_user:
            raise ValidationError("username is required.")
        if not clean_session:
            raise ValidationError("session_id is required.")
        if clean_role not in VALID_CHAT_ROLES:
            raise ValidationError(f"chat role must be one of: {sorted(VALID_CHAT_ROLES)}")
        if not clean_content:
            raise ValidationError("message content cannot be empty.")

        doc = {
            "message_id": uuid.uuid4().hex,
            "username": clean_user,
            "session_id": clean_session,
            "role": clean_role,
            "content": clean_content,
            "evidence_used": evidence_used if evidence_used is not None else [],
            "created_at": _utc_now(),
        }
        chat_history.insert_one(doc)
        return _serialize_doc(doc)

    def get_session_messages(
        self,
        *,
        username: str,
        session_id: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        chat_history = self._require_collection()
        cursor = (
            chat_history.find(
                {
                    "username": str(username).strip().lower(),
                    "session_id": str(session_id).strip(),
                }
            )
            .sort("created_at", ASCENDING)
            .limit(limit)
        )
        return [_serialize_doc(doc) for doc in cursor]

    def list_sessions(self, *, username: str, limit: int = 20) -> list[dict[str, Any]]:
        chat_history = self._require_collection()
        pipeline = [
            {"$match": {"username": str(username).strip().lower()}},
            {"$sort": {"created_at": DESCENDING}},
            {
                "$group": {
                    "_id": "$session_id",
                    "last_message_at": {"$first": "$created_at"},
                    "last_content": {"$first": "$content"},
                    "message_count": {"$sum": 1},
                }
            },
            {"$sort": {"last_message_at": DESCENDING}},
            {"$limit": limit},
        ]
        results = []
        for doc in chat_history.aggregate(pipeline):
            last_dt = doc["last_message_at"]
            results.append(
                {
                    "session_id": doc["_id"],
                    "last_message_at": last_dt.isoformat()
                    if isinstance(last_dt, datetime)
                    else last_dt,
                    "last_content": doc["last_content"],
                    "message_count": doc["message_count"],
                }
            )
        return results
