import socket
import threading
import time
import unittest
from uuid import uuid4

import requests
import uvicorn

from bundle_propensity.api import dependencies
from bundle_propensity.api.main import create_app
from bundle_propensity.config import Settings, get_settings
from bundle_propensity.db import (
    BundleRepository,
    ChatHistoryRepository,
    MongoStore,
    UserRepository,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestStep2ApiAuthBundlesAndDecisionEngine(unittest.TestCase):
    TEST_DB = "bundle_propensity_api_step2_test" + "_" + uuid4().hex[:8]

    @classmethod
    def setUpClass(cls):
        base = get_settings()
        probe = MongoStore(uri=base.mongodb_uri, database=cls.TEST_DB)
        if not probe.is_connected:
            raise unittest.SkipTest("Local MongoDB server is not running.")
        probe.client.drop_database(cls.TEST_DB)
        probe.client.close()
        cls.store = MongoStore(uri=base.mongodb_uri, database=cls.TEST_DB)

        cls.test_settings = Settings(
            **{
                **base.__dict__,
                "mongodb_database": cls.TEST_DB,
                "auth_secret": "test-only-ephemeral-signing-secret-0123456789",
                "api_key": "test-only-api-key-987654321",
            }
        )
        cls.user_repo = UserRepository(cls.store)
        cls.bundle_repo = BundleRepository(cls.store)
        cls.chat_repo = ChatHistoryRepository(cls.store)

        cls.user_repo.create_user("test_admin", "AdminPass123", role="admin")
        cls.user_repo.create_user("test_viewer", "ViewerPass123", role="viewer")

        cls.app = create_app()
        cls.app.dependency_overrides[dependencies.get_app_settings] = lambda: cls.test_settings
        cls.app.dependency_overrides[dependencies.get_mongo_store] = lambda: cls.store
        cls.app.dependency_overrides[dependencies.get_user_repository] = lambda: cls.user_repo
        cls.app.dependency_overrides[dependencies.get_bundle_repository] = lambda: cls.bundle_repo
        cls.app.dependency_overrides[dependencies.get_chat_repository] = lambda: cls.chat_repo

        port = _free_port()
        cls.base_url = f"http://127.0.0.1:{port}"
        config = uvicorn.Config(cls.app, host="127.0.0.1", port=port, log_level="warning")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()

        deadline = time.time() + 15
        while time.time() < deadline:
            try:
                if requests.get(f"{cls.base_url}/health", timeout=1).status_code == 200:
                    break
            except requests.RequestException:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "server", None):
            cls.server.should_exit = True
        if getattr(cls, "thread", None):
            cls.thread.join(timeout=5)
        if getattr(cls, "store", None) and cls.store.client is not None:
            cls.store.client.drop_database(cls.TEST_DB)
            cls.store.client.close()

    def _login(self, username: str, password: str) -> str:
        resp = requests.post(
            f"{self.base_url}/auth/login",
            json={"username": username, "password": password},
            timeout=5,
        )
        self.assertEqual(resp.status_code, 200)
        return resp.json()["access_token"]

    def test_auth_and_api_key_enforcement(self):
        unauth = requests.get(f"{self.base_url}/bundles", timeout=5)
        self.assertEqual(unauth.status_code, 401)

        bad_login = requests.post(
            f"{self.base_url}/auth/login",
            json={"username": "test_viewer", "password": "wrong"},
            timeout=5,
        )
        self.assertEqual(bad_login.status_code, 401)

        bad_key = requests.get(
            f"{self.base_url}/auth/me",
            headers={"X-API-Key": "invalid-key"},
            timeout=5,
        )
        self.assertEqual(bad_key.status_code, 401)

        good_key = requests.get(
            f"{self.base_url}/auth/me",
            headers={"X-API-Key": self.test_settings.api_key},
            timeout=5,
        )
        self.assertEqual(good_key.status_code, 200)
        self.assertEqual(good_key.json()["role"], "admin")

    def test_bundle_generate_save_rbac_approve_archive_and_export(self):
        viewer_token = self._login("test_viewer", "ViewerPass123")
        admin_token = self._login("test_admin", "AdminPass123")
        viewer_headers = {"Authorization": f"Bearer {viewer_token}"}
        admin_headers = {"Authorization": f"Bearer {admin_token}"}

        # Generate real rule-backed bundle suggestions
        gen = requests.post(
            f"{self.base_url}/bundles/generate",
            json={"stock_code": "22698", "limit": 3},
            headers=viewer_headers,
            timeout=15,
        )
        self.assertEqual(gen.status_code, 200)
        gen_body = gen.json()
        self.assertEqual(gen_body["status"], "ready")
        self.assertGreater(len(gen_body["suggestions"]), 0)
        first = gen_body["suggestions"][0]

        # Reject fake product codes
        fake = requests.post(
            f"{self.base_url}/bundles",
            json={
                "name": "Fake Bundle",
                "product_codes": ["NONEXISTENT_1", "NONEXISTENT_2"],
                "description": "Should fail validation",
                "discount_pct": 10.0,
                "evidence": {},
            },
            headers=viewer_headers,
            timeout=5,
        )
        self.assertEqual(fake.status_code, 422)

        # Viewer saves a real draft bundle
        saved = requests.post(
            f"{self.base_url}/bundles",
            json={
                "name": "Regency Collector Trio",
                "product_codes": first["product_codes"],
                "description": first["description"],
                "discount_pct": 10.0,
                "evidence": first["evidence"],
            },
            headers=viewer_headers,
            timeout=5,
        )
        self.assertEqual(saved.status_code, 201)
        bundle = saved.json()
        bundle_id = bundle["bundle_id"]
        self.assertEqual(bundle["status"], "draft")
        self.assertEqual(bundle["created_by"], "test_viewer")

        # Duplicate product set rejected with 409
        dup = requests.post(
            f"{self.base_url}/bundles",
            json={
                "name": "Duplicate Collector Trio",
                "product_codes": list(reversed(first["product_codes"])),
                "description": "Duplicate check",
                "discount_pct": 5.0,
                "evidence": first["evidence"],
            },
            headers=viewer_headers,
            timeout=5,
        )
        self.assertEqual(dup.status_code, 409)

        # Viewer cannot create users, edit, approve, or archive
        self.assertEqual(
            requests.post(
                f"{self.base_url}/auth/users",
                json={"username": "new_user", "password": "Password123", "role": "viewer"},
                headers=viewer_headers,
                timeout=5,
            ).status_code,
            403,
        )
        self.assertEqual(
            requests.patch(
                f"{self.base_url}/bundles/{bundle_id}",
                json={"discount_pct": 15.0},
                headers=viewer_headers,
                timeout=5,
            ).status_code,
            403,
        )
        self.assertEqual(
            requests.post(
                f"{self.base_url}/bundles/{bundle_id}/approve",
                headers=viewer_headers,
                timeout=5,
            ).status_code,
            403,
        )
        self.assertEqual(
            requests.post(
                f"{self.base_url}/bundles/{bundle_id}/archive",
                headers=viewer_headers,
                timeout=5,
            ).status_code,
            403,
        )

        # Admin can create a new viewer account
        created_user = requests.post(
            f"{self.base_url}/auth/users",
            json={"username": "created_viewer", "password": "Password123", "role": "viewer"},
            headers=admin_headers,
            timeout=5,
        )
        self.assertEqual(created_user.status_code, 201)
        self.assertEqual(created_user.json()["role"], "viewer")

        # Admin edits, approves, views audit events, exports CSV, and archives
        edited = requests.patch(
            f"{self.base_url}/bundles/{bundle_id}",
            json={"discount_pct": 15.0, "name": "Regency Afternoon Tea Set"},
            headers=admin_headers,
            timeout=5,
        )
        self.assertEqual(edited.status_code, 200)
        self.assertEqual(edited.json()["discount_pct"], 15.0)

        approved = requests.post(
            f"{self.base_url}/bundles/{bundle_id}/approve",
            headers=admin_headers,
            timeout=5,
        )
        self.assertEqual(approved.status_code, 200)
        self.assertEqual(approved.json()["status"], "approved")

        detail = requests.get(
            f"{self.base_url}/bundles/{bundle_id}",
            headers=viewer_headers,
            timeout=5,
        )
        self.assertEqual(detail.status_code, 200)
        self.assertGreaterEqual(len(detail.json()["events"]), 3)

        csv_resp = requests.get(
            f"{self.base_url}/bundles/export.csv",
            params={"status": "approved"},
            headers=viewer_headers,
            timeout=5,
        )
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("Regency Afternoon Tea Set", csv_resp.text)

        archived = requests.post(
            f"{self.base_url}/bundles/{bundle_id}/archive",
            headers=admin_headers,
            timeout=5,
        )
        self.assertEqual(archived.status_code, 200)
        self.assertEqual(archived.json()["status"], "archived")

    def test_decision_engine_endpoints(self):
        token = self._login("test_viewer", "ViewerPass123")
        headers = {"Authorization": f"Bearer {token}"}

        backtest = requests.get(
            f"{self.base_url}/decision-engine/backtest",
            headers=headers,
            timeout=10,
        )
        self.assertEqual(backtest.status_code, 200)
        self.assertEqual(len(backtest.json()["strategies"]), 3)

        decide = requests.get(
            f"{self.base_url}/decision-engine/customers/17841",
            headers=headers,
            timeout=30,
        )
        self.assertEqual(decide.status_code, 200)
        self.assertIn(decide.json()["decision"], {"Offer bundle", "No offer"})

        sim = requests.post(
            f"{self.base_url}/decision-engine/simulate",
            json={
                "bundle_price": 15.0,
                "discount_pct": 10.0,
                "gross_margin_pct": 35.0,
                "expected_uptake_pct": 20.0,
                "target_customers": 50,
            },
            headers=headers,
            timeout=5,
        )
        self.assertEqual(sim.status_code, 200)
        self.assertTrue(sim.json()["is_user_assumption"])


if __name__ == "__main__":
    unittest.main()
