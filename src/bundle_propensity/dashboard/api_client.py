"""HTTP client for communicating with the Product Bundle Propensity FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

from bundle_propensity.config import get_settings


def get_api_url() -> str:
    """Return configured backend base URL without trailing slash."""
    return (os.getenv("BUNDLE_API_URL") or get_settings().bundle_api_url).rstrip("/")


@st.cache_resource
def _get_session() -> requests.Session:
    return requests.Session()


def extract_api_error(error: requests.RequestException) -> str:
    """Extract a readable server error detail from a Requests exception."""
    response = getattr(error, "response", None)
    if response is not None:
        try:
            body = response.json()
            if isinstance(body, dict) and body.get("detail"):
                return str(body["detail"])
        except ValueError:
            pass
        return f"HTTP {response.status_code}: {response.text[:200]}"
    return str(error)


def _auth_headers(token: str | None) -> dict[str, str]:
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def _get_json(
    path: str,
    params: dict[str, Any] | None = None,
    timeout: int = 30,
    token: str | None = None,
) -> dict[str, Any]:
    response = _get_session().get(
        f"{get_api_url()}{path}",
        params=params,
        headers=_auth_headers(token),
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def _post_json(
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 30,
    token: str | None = None,
) -> dict[str, Any]:
    response = _get_session().post(
        f"{get_api_url()}{path}",
        json=payload,
        headers=_auth_headers(token),
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def _patch_json(
    path: str,
    payload: dict[str, Any],
    timeout: int = 30,
    token: str | None = None,
) -> dict[str, Any]:
    response = _get_session().patch(
        f"{get_api_url()}{path}",
        json=payload,
        headers=_auth_headers(token),
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


# --- Auth ---


def login_user(username: str, password: str) -> dict[str, Any]:
    return _post_json("/auth/login", {"username": username, "password": password}, timeout=10)


def fetch_current_user(token: str) -> dict[str, Any]:
    return _get_json("/auth/me", timeout=5, token=token)


# --- Health & Analytics ---


def fetch_health() -> dict[str, Any]:
    return _get_json("/health", timeout=5)


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_overview() -> dict[str, Any]:
    return _get_json("/analytics/overview")


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_eda_report() -> dict[str, Any]:
    return _get_json("/analytics/eda")


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_features_payload(sample_limit: int = 100) -> dict[str, Any]:
    return _get_json("/analytics/features", params={"sample_limit": sample_limit})


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_pca_data() -> dict[str, Any]:
    return _get_json("/analytics/pca")


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_feature_importance() -> dict[str, Any]:
    return _get_json("/analytics/feature-importance")


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_model_comparison() -> dict[str, Any]:
    return _get_json("/analytics/model-comparison")


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_evaluation() -> dict[str, Any]:
    return _get_json("/analytics/evaluation")


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_rules(limit: int = 500) -> dict[str, Any]:
    return _get_json("/rules", params={"limit": limit})


def fetch_prediction_history(limit: int = 100) -> dict[str, Any]:
    return _get_json("/history", params={"limit": limit}, timeout=10)


def post_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    return _post_json("/predict", payload=payload, timeout=10)


# --- Products & Customers ---


@st.cache_data(ttl="2m", show_spinner=False)
def fetch_products(
    search: str,
    sort_by: str,
    page: int,
    page_size: int,
) -> dict[str, Any]:
    return _get_json(
        "/products",
        params={
            "search": search,
            "sort_by": sort_by,
            "page": page,
            "page_size": page_size,
        },
        timeout=30,
    )


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_customer_ids(search: str, limit: int = 500) -> dict[str, Any]:
    return _get_json("/customers", params={"search": search, "limit": limit}, timeout=30)


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_customer_summary(customer_id: int) -> dict[str, Any]:
    return _get_json(f"/customers/{customer_id}", timeout=30)


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_customer_history(customer_id: int, page: int = 1, page_size: int = 100) -> dict[str, Any]:
    return _get_json(
        f"/customers/{customer_id}/history",
        params={"page": page, "page_size": page_size},
        timeout=30,
    )


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_customer_recommendations(customer_id: int, top_n: int = 10) -> dict[str, Any]:
    return _get_json(
        f"/customers/{customer_id}/recommendations",
        params={"top_n": top_n},
        timeout=60,
    )


def fetch_csv_bytes(path: str, timeout: int = 30, token: str | None = None) -> bytes:
    response = _get_session().get(
        f"{get_api_url()}{path}",
        headers=_auth_headers(token),
        timeout=timeout,
    )
    response.raise_for_status()
    return response.content


# --- Bundle Store ---


def fetch_bundles(
    token: str,
    *,
    status: str | None = None,
    search: str | None = None,
    min_discount: float | None = None,
    max_discount: float | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit}
    if status and status != "all":
        params["status"] = status
    if search and search.strip():
        params["search"] = search.strip()
    if min_discount is not None:
        params["min_discount"] = min_discount
    if max_discount is not None:
        params["max_discount"] = max_discount
    return _get_json("/bundles", params=params, timeout=15, token=token)


def fetch_bundle_detail(token: str, bundle_id: str) -> dict[str, Any]:
    return _get_json(f"/bundles/{bundle_id}", timeout=15, token=token)


def generate_bundle_suggestions(
    token: str,
    *,
    customer_id: int | None = None,
    stock_code: str | None = None,
    limit: int = 5,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"limit": limit}
    if customer_id is not None:
        payload["customer_id"] = int(customer_id)
    if stock_code and stock_code.strip():
        payload["stock_code"] = stock_code.strip()
    return _post_json("/bundles/generate", payload=payload, timeout=30, token=token)


def create_bundle(token: str, payload: dict[str, Any]) -> dict[str, Any]:
    return _post_json("/bundles", payload=payload, timeout=15, token=token)


def update_bundle(token: str, bundle_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return _patch_json(f"/bundles/{bundle_id}", payload=payload, timeout=15, token=token)


def approve_bundle(token: str, bundle_id: str) -> dict[str, Any]:
    return _post_json(f"/bundles/{bundle_id}/approve", timeout=15, token=token)


def archive_bundle(token: str, bundle_id: str) -> dict[str, Any]:
    return _post_json(f"/bundles/{bundle_id}/archive", timeout=15, token=token)


def export_bundles_csv(
    token: str,
    *,
    status: str | None = None,
    search: str | None = None,
) -> bytes:
    params: dict[str, Any] = {}
    if status and status != "all":
        params["status"] = status
    if search and search.strip():
        params["search"] = search.strip()
    response = _get_session().get(
        f"{get_api_url()}/bundles/export.csv",
        params=params,
        headers=_auth_headers(token),
        timeout=15,
    )
    response.raise_for_status()
    return response.content


# --- Decision Engine ---


@st.cache_data(ttl="2m", show_spinner=False)
def fetch_decision_for_customer(token: str, customer_id: int) -> dict[str, Any]:
    return _get_json(f"/decision-engine/customers/{customer_id}", timeout=60, token=token)


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_decision_backtest(token: str) -> dict[str, Any]:
    return _get_json("/decision-engine/backtest", timeout=15, token=token)


def simulate_decision_profit(token: str, payload: dict[str, Any]) -> dict[str, Any]:
    return _post_json("/decision-engine/simulate", payload=payload, timeout=15, token=token)


# --- AI Assistant ---


def send_assistant_chat(
    token: str,
    *,
    message: str,
    session_id: str | None = None,
    confirm_draft: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"message": message}
    if session_id:
        payload["session_id"] = session_id
    if confirm_draft is not None:
        payload["confirm_draft"] = confirm_draft
    return _post_json("/assistant/chat", payload=payload, timeout=60, token=token)


def fetch_assistant_history(token: str, session_id: str) -> dict[str, Any]:
    return _get_json(
        "/assistant/history", params={"session_id": session_id}, timeout=15, token=token
    )
