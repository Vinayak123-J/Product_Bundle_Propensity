"""Dataset generation steps using shared cleansing and feature builders."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from bundle_propensity.config import get_settings
from bundle_propensity.pipeline.data.catalogue import build_product_catalogue
from bundle_propensity.pipeline.data.cleanse import cleanse_transactions
from bundle_propensity.pipeline.data.loader import load_cleaned_transactions
from bundle_propensity.pipeline.features.customer_features import build_customer_bundle_dataset


def run_customer_dataset(
    cleaned_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Build and persist the temporal customer bundle propensity dataset."""
    settings = get_settings()
    target_path = output_path or settings.customer_features_path
    transactions = load_cleaned_transactions(cleaned_path)
    dataset = build_customer_bundle_dataset(transactions)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(target_path, index=False)
    logging.getLogger(__name__).info(
        "%s %s %s %s", "Customer dataset generated:", target_path, "shape:", dataset.shape
    )
    return dataset


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cleanse_transactions()
    run_customer_dataset()
    build_product_catalogue()
