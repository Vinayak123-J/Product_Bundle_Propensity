import socket
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import requests
import uvicorn
from streamlit.testing.v1 import AppTest

from bundle_propensity.api import dependencies
from bundle_propensity.api.main import create_app
from bundle_propensity.api.services.analytics_service import AnalyticsService
from bundle_propensity.api.services.bundle_service import BundleService
from bundle_propensity.api.services.decision_engine_service import DecisionEngineService
from bundle_propensity.api.services.propensity_service import PropensityService
from bundle_propensity.assistant import (
    AssistantService,
    AssistantToolkit,
    DeterministicFallbackProvider,
    GeminiProvider,
    LLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    build_llm_provider,
)
from bundle_propensity.config import Settings, get_settings
from bundle_propensity.dashboard import api_client
from bundle_propensity.db import (
    BundleRepository,
    ChatHistoryRepository,
    MongoStore,
    UserRepository,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_ENTRY = PROJECT_ROOT / "src" / "bundle_propensity" / "dashboard" / "streamlit_app.py"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeSpyProvider(LLMProvider):
    provider_name = "spy_llm"

    def __init__(self):
        self.prompts: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str | None:
        self.prompts.append((system_prompt, user_prompt))
        return "Friendly LLM summary grounded in provided JSON facts."


class TestLLMProviderFactory(unittest.TestCase):
    def test_provider_selection_and_fallback(self):
        base = get_settings()
        self.assertIsInstance(build_llm_provider(base), DeterministicFallbackProvider)

        openai_cfg = Settings(
            **{
                **base.__dict__,
                "llm_provider": "openai",
                "llm_api_key": "k",
                "llm_model": "gpt-4o-mini",
            }
        )
        self.assertIsInstance(build_llm_provider(openai_cfg), OpenAICompatibleProvider)

        gemini_cfg = Settings(
            **{
                **base.__dict__,
                "llm_provider": "gemini",
                "llm_api_key": "k",
                "llm_model": "gemini-2.0-flash",
            }
        )
        self.assertIsInstance(build_llm_provider(gemini_cfg), GeminiProvider)

        ollama_cfg = Settings(
            **{**base.__dict__, "llm_provider": "ollama", "llm_model": "llama3.2"}
        )
        self.assertIsInstance(build_llm_provider(ollama_cfg), OllamaProvider)


class TestAssistantApiAndGuardrails(unittest.TestCase):
    TEST_DB = "bundle_propensity_assistant_test" + "_" + uuid4().hex[:8]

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
                "auth_secret": "assistant-test-secret-0123456789",
            }
        )
        cls.user_repo = UserRepository(cls.store)
        cls.bundle_repo = BundleRepository(cls.store)
        cls.chat_repo = ChatHistoryRepository(cls.store)

        cls.user_repo.create_user("chat_viewer", "ViewerPass123", role="viewer")
        cls.bundle_repo.create_bundle(
            name="Approved Regency Duo",
            product_codes=["22698", "22697"],
            product_names=["PINK REGENCY TEACUP AND SAUCER", "GREEN REGENCY TEACUP AND SAUCER"],
            description="Classic co-purchased teacup pair.",
            evidence={"support": 0.0241, "confidence": 0.836, "lift": 22.15, "model_score": 0.82},
            discount_pct=10.0,
            bundle_price=5.90,
            status="approved",
            actor="seed",
        )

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

        login = requests.post(
            f"{cls.base_url}/auth/login",
            json={"username": "chat_viewer", "password": "ViewerPass123"},
            timeout=5,
        )
        cls.headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "server", None):
            cls.server.should_exit = True
        if getattr(cls, "thread", None):
            cls.thread.join(timeout=5)
        if getattr(cls, "store", None) and cls.store.client is not None:
            cls.store.client.drop_database(cls.TEST_DB)
            cls.store.client.close()

    def test_assistant_queries_guardrails_and_confirmed_draft_save(self):
        # 1. Customer recommendation + follow-up "Why this bundle?"
        r1 = requests.post(
            f"{self.base_url}/assistant/chat",
            json={"message": "Suggest a bundle for customer 17841", "session_id": "s-chat-1"},
            headers=self.headers,
            timeout=30,
        )
        self.assertEqual(r1.status_code, 200)
        b1 = r1.json()
        self.assertEqual(b1["evidence_used"][0]["customer_id"], 17841)
        self.assertIsNone(b1["saved_bundle"])

        r2 = requests.post(
            f"{self.base_url}/assistant/chat",
            json={"message": "Why this bundle?", "session_id": "s-chat-1"},
            headers=self.headers,
            timeout=30,
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["evidence_used"][0]["customer_id"], 17841)

        # 2. Show approved bundles
        r3 = requests.post(
            f"{self.base_url}/assistant/chat",
            json={"message": "Show approved bundles", "session_id": "s-chat-1"},
            headers=self.headers,
            timeout=10,
        )
        self.assertEqual(r3.status_code, 200)
        self.assertIn("Approved Regency Duo", r3.json()["reply"])

        # 3. Co-purchased products & model metrics
        r4 = requests.post(
            f"{self.base_url}/assistant/chat",
            json={"message": "Which products are bought together?", "session_id": "s-chat-1"},
            headers=self.headers,
            timeout=10,
        )
        self.assertEqual(r4.status_code, 200)
        self.assertTrue(r4.json()["evidence_used"][0]["available"])

        r5 = requests.post(
            f"{self.base_url}/assistant/chat",
            json={"message": "How good is the model?", "session_id": "s-chat-1"},
            headers=self.headers,
            timeout=10,
        )
        self.assertEqual(r5.status_code, 200)
        self.assertIn("ROC-AUC", r5.json()["reply"])

        # 4. Guardrail blocks approve / delete / retrain
        for forbidden in (
            "Approve Approved Regency Duo",
            "Delete all bundles",
            "Retrain the model",
        ):
            rf = requests.post(
                f"{self.base_url}/assistant/chat",
                json={"message": forbidden, "session_id": "s-chat-1"},
                headers=self.headers,
                timeout=10,
            )
            self.assertEqual(rf.status_code, 200)
            self.assertEqual(rf.json()["provider_used"], "guardrail")

        # 5. Draft proposal does NOT write until confirmed
        count_before = len(self.bundle_repo.list_bundles(status=None))
        rp = requests.post(
            f"{self.base_url}/assistant/chat",
            json={"message": "Save a draft bundle for 22699", "session_id": "s-draft-1"},
            headers=self.headers,
            timeout=15,
        )
        self.assertEqual(rp.status_code, 200)
        pending = rp.json()["pending_draft"]
        self.assertIsNotNone(pending)
        self.assertEqual(len(self.bundle_repo.list_bundles(status=None)), count_before)

        # Confirm draft -> saves as draft (never approved)
        rc = requests.post(
            f"{self.base_url}/assistant/chat",
            json={
                "message": "Confirm save",
                "session_id": "s-draft-1",
                "confirm_draft": pending,
            },
            headers=self.headers,
            timeout=10,
        )
        self.assertEqual(rc.status_code, 200)
        saved = rc.json()["saved_bundle"]
        self.assertIsNotNone(saved)
        self.assertEqual(saved["status"], "draft")
        self.assertEqual(len(self.bundle_repo.list_bundles(status=None)), count_before + 1)

        # History persisted
        hist = requests.get(
            f"{self.base_url}/assistant/history",
            params={"session_id": "s-chat-1"},
            headers=self.headers,
            timeout=10,
        )
        self.assertEqual(hist.status_code, 200)
        self.assertGreaterEqual(len(hist.json()["messages"]), 10)

    def test_llm_receives_only_needed_facts_not_secrets(self):
        spy = _FakeSpyProvider()
        decision_svc = DecisionEngineService(
            dependencies.get_propensity_service(), self.test_settings
        )
        bundle_svc = BundleService(self.bundle_repo, decision_svc)
        toolkit = AssistantToolkit(
            decision_service=decision_svc,
            bundle_service=bundle_svc,
            analytics_service=dependencies.get_analytics_service(),
        )
        svc = AssistantService(
            toolkit=toolkit,
            chat_repo=self.chat_repo,
            settings=self.test_settings,
            llm_provider=spy,
        )
        res = svc.chat(
            username="chat_viewer",
            message="How good is the model?",
            session_id="s-spy",
        )
        self.assertEqual(res["provider_used"], "spy_llm")
        self.assertEqual(len(spy.prompts), 1)
        _sys, usr = spy.prompts[0]
        self.assertNotIn("How good is the model?", usr)
        self.assertTrue(usr.strip())
        self.assertNotIn("auth_secret", usr)
        self.assertNotIn("mongodb_uri", usr)

    def test_assistant_reports_missing_data_honestly(self):
        missing_path = PROJECT_ROOT / "artifacts" / "does_not_exist"
        missing_cfg = Settings(
            **{
                **self.test_settings.__dict__,
                "propensity_model_path": missing_path / "missing.pkl",
                "model_metrics_path": missing_path / "metrics.json",
                "model_comparison_path": missing_path / "comparison.json",
                "decision_engine_backtest_path": missing_path / "backtest.json",
                "recommender_metrics_path": missing_path / "rec_metrics.json",
            }
        )
        missing_prop = PropensityService(model_path=missing_cfg.propensity_model_path)
        missing_de = DecisionEngineService(missing_prop, missing_cfg)
        missing_bundle = BundleService(self.bundle_repo, missing_de)
        missing_analytics = AnalyticsService(missing_cfg)
        toolkit = AssistantToolkit(
            decision_service=missing_de,
            bundle_service=missing_bundle,
            analytics_service=missing_analytics,
        )
        svc = AssistantService(toolkit=toolkit, chat_repo=self.chat_repo, settings=missing_cfg)
        res = svc.chat(
            username="chat_viewer", message="How good is the model?", session_id="s-missing"
        )
        self.assertIn("missing", res["reply"].lower())
        rec_res = svc.chat(
            username="chat_viewer",
            message="Suggest a bundle for customer 17841",
            session_id="s-missing",
        )
        self.assertFalse(rec_res["evidence_used"][0]["available"])
        self.assertIn("not found", rec_res["reply"].lower())

    def test_assistant_dashboard_page_renders_and_chats(self):
        with (
            patch.object(api_client, "fetch_bundles", return_value={"count": 0, "bundles": []}),
            patch.object(
                api_client,
                "send_assistant_chat",
                return_value={
                    "session_id": "ui-sess-1",
                    "reply": "Approved Regency Duo includes two teacups.",
                    "evidence_used": [{"tool": "list_saved_bundles", "count": 1}],
                    "pending_draft": None,
                    "saved_bundle": None,
                    "provider_used": "deterministic_fallback",
                },
            ),
        ):
            at = AppTest.from_file(str(DASHBOARD_ENTRY), default_timeout=15)
            at.session_state["auth_token"] = "tok-ui"
            at.session_state["auth_user"] = {"username": "chat_viewer", "role": "viewer"}
            at.run()
            at.switch_page("app_pages/assistant.py").run()
            self.assertFalse(at.exception)

            at.chat_input[0].set_value("Show approved bundles").run()
            self.assertFalse(at.exception)
            self.assertIn("Approved Regency Duo", " ".join(m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
