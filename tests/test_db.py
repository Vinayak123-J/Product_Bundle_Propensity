import unittest
from uuid import uuid4

from bundle_propensity.config import get_settings
from bundle_propensity.db import (
    BundleNotFoundError,
    BundleRepository,
    ChatHistoryRepository,
    DuplicateBundleError,
    DuplicateUserError,
    MongoStore,
    UserRepository,
    ValidationError,
    compute_bundle_signature,
    hash_password,
    verify_password,
)


class TestPasswordSecurity(unittest.TestCase):
    def test_hash_and_verify(self):
        pw_hash = hash_password("StrongPass123")
        self.assertTrue(pw_hash.startswith("pbkdf2_sha256$"))
        self.assertTrue(verify_password("StrongPass123", pw_hash))
        self.assertFalse(verify_password("WrongPass123", pw_hash))

    def test_short_password_rejected(self):
        with self.assertRaises(ValueError):
            hash_password("123")


class TestMongoDatabaseLayer(unittest.TestCase):
    TEST_DB = "bundle_propensity_test_step1" + "_" + uuid4().hex[:8]

    @classmethod
    def setUpClass(cls):
        settings = get_settings()
        cls.store = MongoStore(uri=settings.mongodb_uri, database=cls.TEST_DB)
        if not cls.store.is_connected:
            raise unittest.SkipTest("Local MongoDB server is not running.")
        # Also verify index setup on the configured production DB without modifying documents.
        prod_store = MongoStore(uri=settings.mongodb_uri, database=settings.mongodb_database)
        prod_store.ensure_indexes()
        cls.prod_store = prod_store

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "store", None) and cls.store.client is not None:
            cls.store.client.drop_database(cls.TEST_DB)
            cls.store.client.close()
        if getattr(cls, "prod_store", None) and cls.prod_store.client is not None:
            cls.prod_store.client.close()

    def setUp(self):
        for name in ("users", "bundles", "bundle_events", "chat_history", "prediction_logs"):
            self.store.db[name].delete_many({})

    def test_indexes_created(self):
        self.assertIn("uq_users_username", self.store.users.index_information())
        self.assertIn("uq_bundles_bundle_id", self.store.bundles.index_information())
        self.assertIn("uq_active_bundle_signature", self.store.bundles.index_information())
        self.assertIn("idx_bundle_events_bundle_ts", self.store.bundle_events.index_information())
        self.assertIn("idx_chat_user_session_ts", self.store.chat_history.index_information())

    def test_user_lifecycle_and_duplicate_rejection(self):
        users = UserRepository(self.store)
        admin = users.create_user("Alice_Admin", "AdminPass99", role="admin")
        self.assertEqual(admin["username"], "alice_admin")
        self.assertEqual(admin["role"], "admin")
        self.assertNotIn("password_hash", admin)

        auth = users.authenticate("alice_admin", "AdminPass99")
        self.assertIsNotNone(auth)
        self.assertEqual(auth["role"], "admin")
        self.assertIsNone(users.authenticate("alice_admin", "BadPass"))

        with self.assertRaises(DuplicateUserError):
            users.create_user("alice_admin", "AnotherPass123", role="viewer")

        with self.assertRaises(ValidationError):
            users.create_user("bob", "ValidPass123", role="superadmin")

    def test_bundle_crud_duplicate_prevention_and_audit_events(self):
        bundles = BundleRepository(self.store)
        created = bundles.create_bundle(
            name="Regency Teacup Trio",
            product_codes=["22698", "22697", "22699"],
            product_names=["PINK REGENCY TEACUP", "GREEN REGENCY TEACUP", "ROSES REGENCY TEACUP"],
            description="Co-purchased porcelain teacup trio.",
            evidence={"support": 0.0205, "confidence": 0.7115, "lift": 24.65, "model_score": 0.81},
            discount_pct=10.0,
            bundle_price=8.85,
            status="draft",
            actor="alice_admin",
        )
        self.assertEqual(created["status"], "draft")
        self.assertEqual(created["discounted_price"], 7.97)
        self.assertEqual(
            created["bundle_signature"], compute_bundle_signature(["22699", "22697", "22698"])
        )

        # Same product set in reversed order must be blocked as duplicate
        with self.assertRaises(DuplicateBundleError):
            bundles.create_bundle(
                name="Duplicate Teacup Set",
                product_codes=["22699", "22697", "22698"],
                product_names=["ROSES", "GREEN", "PINK"],
                description="Duplicate check.",
                evidence={"support": 0.02, "confidence": 0.7, "lift": 20.0, "model_score": 0.8},
                discount_pct=5.0,
                bundle_price=8.85,
                actor="alice_admin",
            )

        updated = bundles.update_bundle(
            created["bundle_id"],
            actor="alice_admin",
            discount_pct=15.0,
            name="Regency Teacup Set",
        )
        self.assertEqual(updated["discount_pct"], 15.0)
        self.assertEqual(updated["discounted_price"], 7.52)

        approved = bundles.set_status(
            created["bundle_id"], new_status="approved", actor="alice_admin"
        )
        self.assertEqual(approved["status"], "approved")
        self.assertEqual(len(bundles.list_bundles(status="approved", search="Regency")), 1)

        archived = bundles.set_status(
            created["bundle_id"], new_status="archived", actor="alice_admin"
        )
        self.assertEqual(archived["status"], "archived")

        # Archiving allows creating a fresh active bundle with the same products
        recreated = bundles.create_bundle(
            name="Regency Teacup Refresh",
            product_codes=["22698", "22697"],
            product_names=["PINK", "GREEN"],
            description="New 2-piece set.",
            evidence={"support": 0.024, "confidence": 0.836, "lift": 22.15, "model_score": 0.78},
            discount_pct=0.0,
            bundle_price=5.90,
            actor="alice_admin",
        )
        self.assertEqual(recreated["status"], "draft")

        events = bundles.get_events(bundle_id=created["bundle_id"])
        self.assertEqual(
            [e["action"] for e in events], ["archived", "approved", "updated", "created"]
        )

        with self.assertRaises(BundleNotFoundError):
            bundles.set_status("missing-id", new_status="approved", actor="alice_admin")

        with self.assertRaises(ValidationError):
            bundles.create_bundle(
                name="Single Item",
                product_codes=["22698"],
                product_names=["PINK"],
                description="Too small",
                evidence={},
                actor="alice_admin",
            )

    def test_chat_history_persistence(self):
        chats = ChatHistoryRepository(self.store)
        chats.append_message(
            username="viewer1",
            session_id="sess-1",
            role="user",
            content="Suggest a bundle for customer 17841",
        )
        chats.append_message(
            username="viewer1",
            session_id="sess-1",
            role="assistant",
            content="Recommended Regency Teacup bundle based on lift 24.65.",
            evidence_used=[{"source": "decision_engine", "customer_id": 17841}],
        )
        msgs = chats.get_session_messages(username="viewer1", session_id="sess-1")
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[1]["evidence_used"][0]["customer_id"], 17841)
        sessions = chats.list_sessions(username="viewer1")
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0]["message_count"], 2)


if __name__ == "__main__":
    unittest.main()
