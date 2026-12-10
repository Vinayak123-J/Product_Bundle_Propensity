"""Database access layer: MongoDB connection, password security, and repositories."""

from bundle_propensity.db.mongo_store import MongoStore
from bundle_propensity.db.repositories import (
    BundleNotFoundError,
    BundleRepository,
    ChatHistoryRepository,
    DatabaseError,
    DatabaseUnavailableError,
    DuplicateBundleError,
    DuplicateUserError,
    UserNotFoundError,
    UserRepository,
    ValidationError,
    compute_bundle_signature,
)
from bundle_propensity.db.security import hash_password, verify_password

__all__ = [
    "BundleNotFoundError",
    "BundleRepository",
    "ChatHistoryRepository",
    "DatabaseError",
    "DatabaseUnavailableError",
    "DuplicateBundleError",
    "DuplicateUserError",
    "MongoStore",
    "UserNotFoundError",
    "UserRepository",
    "ValidationError",
    "compute_bundle_signature",
    "hash_password",
    "verify_password",
]
