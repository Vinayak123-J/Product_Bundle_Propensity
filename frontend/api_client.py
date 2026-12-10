"""HTTP client for communicating with the Product Bundle Propensity FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def get_api_url() -> str:
    """Return configured backend base URL without trailing slash."""
    return os.getenv("BUNDLE_API_URL", "http://127.0.0.1:8000").rstrip("/")


@st.cache_resource
def _get_session() -> requests.Session:
    return requests.Session()


def _get_json(path: str, params: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    response = _get_session().get(f"{get_api_url()}{path}", params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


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
    response = _get_session().post(
        f"{get_api_url()}/predict",
        json=payload,
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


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


def fetch_csv_bytes(path: str, timeout: int = 30) -> bytes:
    response = _get_session().get(f"{get_api_url()}{path}", timeout=timeout)
    response.raise_for_status()
    return response.content
