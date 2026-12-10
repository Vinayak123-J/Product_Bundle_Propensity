"""Analytics and reporting service serving processed datasets and evaluation artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bundle_propensity.config import Settings, get_settings


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    clean = df.replace([np.inf, -np.inf], np.nan).astype(object)
    clean = clean.where(pd.notna(clean), None)
    return clean.to_dict(orient="records")


class AnalyticsService:
    """Reads precomputed ML evaluation reports, EDA summaries, and engineered features."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def get_metrics(self) -> dict[str, Any]:
        if not self.settings.model_metrics_path.exists():
            raise FileNotFoundError("Train the propensity model first.")
        return _read_json(self.settings.model_metrics_path)

    def get_model_comparison(self) -> dict[str, Any]:
        return _read_json(self.settings.model_comparison_path)

    def get_eda_report(self) -> dict[str, Any]:
        return _read_json(self.settings.eda_report_path)

    def get_overview(self) -> dict[str, Any]:
        metrics = _read_json(self.settings.model_metrics_path)
        customer_df = (
            pd.read_csv(self.settings.customer_features_path)
            if self.settings.customer_features_path.exists()
            else pd.DataFrame()
        )
        if customer_df.empty:
            return {
                "customer_records": 0,
                "bundle_target_rate": 0.0,
                "bundle_counts": {"No Bundle": 0, "Bundle": 0},
                "metrics": metrics,
            }

        counts = customer_df["bundle_purchased"].value_counts().to_dict()
        return {
            "customer_records": int(len(customer_df)),
            "bundle_target_rate": float(customer_df["bundle_purchased"].mean()),
            "bundle_counts": {
                "No Bundle": int(counts.get(0, 0)),
                "Bundle": int(counts.get(1, 0)),
            },
            "feature_defaults": {
                col: float(val)
                for col, val in customer_df.mean(numeric_only=True).to_dict().items()
            },
            "metrics": metrics,
        }

    def get_customer_features_payload(self, sample_limit: int = 100) -> dict[str, Any]:
        if not self.settings.customer_features_path.exists():
            return {"available": False, "rows": [], "numeric_columns": [], "defaults": {}}
        df = pd.read_csv(self.settings.customer_features_path)
        numeric_cols = [
            col
            for col in df.select_dtypes("number").columns
            if col not in ("CustomerID", "bundle_purchased")
        ]
        defaults = {
            col: float(val)
            for col, val in df.mean(numeric_only=True).to_dict().items()
        }
        return {
            "available": True,
            "total_rows": int(len(df)),
            "numeric_columns": numeric_cols,
            "defaults": defaults,
            "sample_rows": _df_to_records(df.head(sample_limit)),
            "all_rows": _df_to_records(df),
        }

    def get_scaling_and_pca(self) -> dict[str, Any]:
        corr_matrix: dict[str, Any] = {}
        if self.settings.customer_features_path.exists():
            df = pd.read_csv(self.settings.customer_features_path)
            numeric = df.select_dtypes("number").drop(
                columns=["CustomerID", "bundle_purchased", "observation_end"],
                errors="ignore",
            )
            if not numeric.empty:
                corr = numeric.corr().round(4)
                corr_matrix = {
                    "columns": corr.columns.tolist(),
                    "values": corr.fillna(0).values.tolist(),
                }

        pca_rows: list[dict[str, Any]] = []
        if self.settings.pca_components_path.exists():
            pca_df = pd.read_csv(self.settings.pca_components_path)
            pca_rows = _df_to_records(pca_df)

        return {
            "correlation": corr_matrix,
            "pca_report": _read_json(self.settings.pca_report_path),
            "pca_components": pca_rows,
        }

    def get_feature_selection_and_importance(self) -> dict[str, Any]:
        importance_rows: list[dict[str, Any]] = []
        if self.settings.feature_importance_path.exists():
            imp_df = pd.read_csv(self.settings.feature_importance_path)
            importance_rows = _df_to_records(imp_df)
        return {
            "feature_selection": _read_json(self.settings.feature_selection_path),
            "feature_importance": importance_rows,
        }

    def get_evaluation_details(self) -> dict[str, Any]:
        roc_rows: list[dict[str, Any]] = []
        if self.settings.roc_curve_path.exists():
            roc_rows = _df_to_records(pd.read_csv(self.settings.roc_curve_path))
        return {
            "metrics": _read_json(self.settings.model_metrics_path),
            "confusion_matrix": _read_json(self.settings.confusion_matrix_path),
            "roc_curve": roc_rows,
            "recommender_metrics": _read_json(self.settings.recommender_metrics_path),
        }

    def get_rules(self, limit: int = 20) -> dict[str, Any]:
        if not self.settings.association_rules_path.exists():
            raise FileNotFoundError("Generate association rules first.")
        df = pd.read_csv(self.settings.association_rules_path)
        if limit > 0:
            df = df.head(limit)
        return {"count": len(df), "rules": _df_to_records(df)}
