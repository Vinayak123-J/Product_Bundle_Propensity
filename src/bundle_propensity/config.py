"""Centralized project paths and runtime settings."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS = PROJECT_ROOT / "reports"
MODELS = PROJECT_ROOT / "models"
PAIR_MODEL = MODELS / "pairs.joblib"
METADATA = MODELS / "metadata.json"
METRICS = REPORTS / "metrics.json"
_FALLBACK_AUTH_SECRET = secrets.token_hex(32)


@dataclass(frozen=True)
class Settings:
    """Application paths and environment configuration."""

    project_root: Path
    data_dir: Path
    raw_retail_path: Path
    cleaned_transactions_path: Path
    customer_features_path: Path
    transformed_customer_features_path: Path
    minmax_customer_features_path: Path
    product_catalogue_path: Path

    artifacts_dir: Path
    models_dir: Path
    reports_dir: Path

    propensity_model_path: Path
    recommender_model_path: Path
    feature_scalers_path: Path

    eda_report_path: Path
    feature_selection_path: Path
    pca_report_path: Path
    pca_components_path: Path
    association_rules_path: Path
    model_comparison_path: Path
    model_metrics_path: Path
    confusion_matrix_path: Path
    feature_importance_path: Path
    roc_curve_path: Path
    test_predictions_path: Path
    recommender_metrics_path: Path
    recommender_test_predictions_path: Path
    decision_engine_backtest_path: Path

    api_host: str
    api_port: int
    bundle_api_url: str
    mongodb_uri: str
    mongodb_database: str

    auth_secret: str
    auth_token_ttl_seconds: int
    api_key: str
    bootstrap_admin_user: str
    bootstrap_admin_password: str
    bootstrap_viewer_user: str
    bootstrap_viewer_password: str

    llm_provider: str
    llm_api_key: str
    llm_model: str
    llm_base_url: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load environment configuration once and return immutable Settings."""
    load_dotenv(PROJECT_ROOT / ".env")

    data_dir = PROJECT_ROOT / "data"
    artifacts_dir = PROJECT_ROOT
    models_dir = MODELS
    reports_dir = REPORTS

    return Settings(
        project_root=PROJECT_ROOT,
        data_dir=data_dir,
        raw_retail_path=data_dir / "raw" / "online_retail_II.xlsx",
        cleaned_transactions_path=data_dir / "processed" / "cleaned_online_retail.csv",
        customer_features_path=data_dir / "processed" / "customer_data.csv",
        transformed_customer_features_path=data_dir / "processed" / "transformed_customer_data.csv",
        minmax_customer_features_path=data_dir / "processed" / "minmax_scaled_customer_data.csv",
        product_catalogue_path=data_dir / "processed" / "product_catalogue.csv",
        artifacts_dir=artifacts_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        propensity_model_path=models_dir / "propensity_model.pkl",
        recommender_model_path=models_dir / "product_recommender_model.pkl",
        feature_scalers_path=models_dir / "feature_scalers.pkl",
        eda_report_path=reports_dir / "eda_report.json",
        feature_selection_path=reports_dir / "feature_selection.json",
        pca_report_path=reports_dir / "pca_report.json",
        pca_components_path=reports_dir / "pca_components.csv",
        association_rules_path=reports_dir / "association_rules.csv",
        model_comparison_path=reports_dir / "model_comparison.json",
        model_metrics_path=reports_dir / "model_metrics.json",
        confusion_matrix_path=reports_dir / "confusion_matrix.json",
        feature_importance_path=reports_dir / "feature_importance.csv",
        roc_curve_path=reports_dir / "roc_curve.csv",
        test_predictions_path=reports_dir / "test_predictions.csv",
        recommender_metrics_path=reports_dir / "product_recommender_metrics.json",
        recommender_test_predictions_path=reports_dir / "product_recommender_test_predictions.csv",
        decision_engine_backtest_path=reports_dir / "decision_engine_backtest.json",
        api_host=os.getenv("API_HOST", "127.0.0.1"),
        api_port=int(os.getenv("API_PORT", "8000")),
        bundle_api_url=os.getenv("BUNDLE_API_URL", "http://127.0.0.1:8000"),
        mongodb_uri=os.getenv("MONGO_URI") or os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
        mongodb_database=os.getenv("MONGO_DB")
        or os.getenv("MONGODB_DATABASE", "bundle_propensity"),
        auth_secret=os.getenv("AUTH_SECRET") or _FALLBACK_AUTH_SECRET,
        auth_token_ttl_seconds=int(os.getenv("AUTH_TOKEN_TTL_SECONDS", "28800")),
        api_key=os.getenv("API_KEY", ""),
        bootstrap_admin_user=os.getenv("BOOTSTRAP_ADMIN_USER", ""),
        bootstrap_admin_password=os.getenv("BOOTSTRAP_ADMIN_PASSWORD", ""),
        bootstrap_viewer_user=os.getenv("BOOTSTRAP_VIEWER_USER", ""),
        bootstrap_viewer_password=os.getenv("BOOTSTRAP_VIEWER_PASSWORD", ""),
        llm_provider=os.getenv("LLM_PROVIDER", "none").strip().lower(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "").strip(),
    )
