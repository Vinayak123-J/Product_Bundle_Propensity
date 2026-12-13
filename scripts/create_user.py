"""CLI helper to create or inspect user accounts in MongoDB."""

from __future__ import annotations

import argparse
import getpass
import logging

from bundle_propensity.db import MongoStore, UserRepository


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a dashboard/API user in MongoDB.")
    parser.add_argument("--username", required=True)
    parser.add_argument("--role", choices=["admin", "viewer"], default="viewer")
    args = parser.parse_args()

    password = getpass.getpass("Password (min 6 chars): ")
    store = MongoStore()
    if not store.is_connected:
        raise SystemExit("Error: MongoDB is not connected.")
    user = UserRepository(store).create_user(args.username, password, role=args.role)
    logging.getLogger(__name__).info(
        f"Created user '{user['username']}' with role '{user['role']}'."
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
