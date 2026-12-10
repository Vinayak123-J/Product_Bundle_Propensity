"""Propensity inference service backed by the serialized sklearn pipeline."""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from bundle_propensity.config import get_settings


class PropensityService:
    """Loads and serves the trained customer bundle propensity classifier."""

    def __init__(self, model_path: Path | None = None):
        settings = get_settings()
        self.model_path = Path(model_path or settings.propensity_model_path)
        self.model = None
        self.expected_cols: list[str] = []
        if self.model_path.exists() and self.model_path.stat().st_size > 0:
            self._load()

    def _load(self) -> None:
        with self.model_path.open("rb") as file:
            self.model = pickle.load(file)
        self.expected_cols = list(self.model.feature_names_in_)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def ensure_loaded(self) -> None:
        if self.model is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(f"Propensity model not found: {self.model_path}")
        if self.model_path.stat().st_size == 0:
            raise ValueError(f"Propensity model file is empty: {self.model_path}")
        self._load()

    def predict_probability(self, data: dict) -> float:
        self.ensure_loaded()
        missing_cols = [col for col in self.expected_cols if col not in data]
        if missing_cols:
            raise ValueError(f"Missing input features: {missing_cols}")

        df = pd.DataFrame([{col: data[col] for col in self.expected_cols}])
        probabilities = self.model.predict_proba(df)[0]
        classes = list(self.model.classes_)
        if 1 not in classes:
            raise ValueError("Model was not trained with positive class 1.")
        return float(probabilities[classes.index(1)])

    def score_customer(self, data: dict) -> dict[str, object]:
        probability = self.predict_probability(data)
        if probability >= 0.70:
            suggestion = "High Propensity: Offer a premium product bundle."
        elif probability >= 0.40:
            suggestion = "Medium Propensity: Offer a discounted product bundle."
        else:
            suggestion = "Low Propensity: Offer product recommendations."

        return {
            "propensity_score": round(probability, 4),
            "percentage": f"{probability * 100:.2f}%",
            "recommendation": suggestion,
        }
