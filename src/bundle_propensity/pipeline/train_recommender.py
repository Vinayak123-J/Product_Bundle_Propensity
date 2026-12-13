"""Train chronological 30-day customer-product recommendation model."""

from __future__ import annotations

import json
import logging
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from bundle_propensity.config import get_settings
from bundle_propensity.pipeline.data.loader import load_cleaned_transactions, load_product_catalogue
from bundle_propensity.pipeline.features.product_features import (
    FEATURE_COLUMNS,
    build_pair_features,
)

HORIZON_DAYS = 30
MIN_HISTORY_DAYS = 90
ACTIVE_CUSTOMER_DAYS = 180
MIN_PRODUCT_INVOICES = 3
NEGATIVES_PER_CUSTOMER = 30
RANDOM_STATE = 42


def snapshot_pairs(
    transactions: pd.DataFrame,
    cutoff: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Build positive/negative customer-product pairs for a single temporal cutoff."""
    history = transactions.loc[transactions["InvoiceDate"] < cutoff]
    future = transactions.loc[
        (transactions["InvoiceDate"] >= cutoff)
        & (transactions["InvoiceDate"] < cutoff + pd.Timedelta(days=HORIZON_DAYS))
    ]
    if history.empty or future.empty:
        return pd.DataFrame()

    customer_activity = history.groupby("CustomerID").agg(last_purchase=("InvoiceDate", "max"))
    active_customers = customer_activity.index[
        (cutoff - customer_activity["last_purchase"]).dt.days <= ACTIVE_CUSTOMER_DAYS
    ]
    if len(active_customers) == 0:
        return pd.DataFrame()

    product_invoice_counts = history.groupby("StockCode")["InvoiceNo"].nunique()
    eligible_products = product_invoice_counts[
        product_invoice_counts >= MIN_PRODUCT_INVOICES
    ].index.to_numpy(dtype=str)
    if len(eligible_products) == 0:
        return pd.DataFrame()

    bought_next = (
        future.groupby("CustomerID")["StockCode"]
        .agg(lambda values: set(values.astype(str)))
        .to_dict()
    )
    rows = []
    for customer_id in active_customers:
        positive = set(bought_next.get(customer_id, ())).intersection(eligible_products)
        for stock_code in positive:
            rows.append((int(customer_id), str(stock_code), 1))

        positive_set = set(positive)
        negative_count = min(NEGATIVES_PER_CUSTOMER, len(eligible_products) - len(positive_set))
        if negative_count <= 0:
            continue
        chosen: set[str] = set()
        while len(chosen) < negative_count:
            needed = negative_count - len(chosen)
            batch = rng.choice(
                eligible_products,
                size=min(len(eligible_products), max(needed * 2, 32)),
                replace=False,
            )
            chosen.update(str(code) for code in batch if code not in positive_set)
        for stock_code in chosen:
            rows.append((int(customer_id), str(stock_code), 0))

    pairs = pd.DataFrame(rows, columns=["CustomerID", "StockCode", "target"])
    if pairs.empty:
        return pairs

    negative_counts = pairs.loc[pairs["target"].eq(0)].groupby("CustomerID").size()
    candidate_count = len(eligible_products)
    positive_counts = pairs.loc[pairs["target"].eq(1)].groupby("CustomerID").size()
    negative_population = candidate_count - positive_counts
    pairs["sample_weight"] = 1.0
    negative_mask = pairs["target"].eq(0)
    pairs.loc[negative_mask, "sample_weight"] = pairs.loc[negative_mask, "CustomerID"].map(
        negative_population
    ).fillna(candidate_count) / pairs.loc[negative_mask, "CustomerID"].map(negative_counts)
    pairs["snapshot"] = cutoff
    feature_rows = build_pair_features(history, pairs, cutoff)
    feature_rows["target"] = pairs["target"].to_numpy()
    feature_rows["sample_weight"] = pairs["sample_weight"].to_numpy()
    feature_rows["snapshot"] = cutoff
    return feature_rows


def create_samples(transactions: pd.DataFrame) -> pd.DataFrame:
    """Create stacked chronological training samples across 30-day rolling snapshots."""
    first_date = transactions["InvoiceDate"].min().normalize()
    last_date = transactions["InvoiceDate"].max().normalize()
    snapshots = pd.date_range(
        first_date + pd.Timedelta(days=MIN_HISTORY_DAYS),
        last_date - pd.Timedelta(days=HORIZON_DAYS),
        freq=f"{HORIZON_DAYS}D",
    )
    if len(snapshots) < 5:
        raise ValueError(
            "Not enough dated transaction history for a chronological 30-day training/test split."
        )

    rng = np.random.default_rng(RANDOM_STATE)
    sample_frames = []
    for index, cutoff in enumerate(snapshots, start=1):
        frame = snapshot_pairs(transactions, cutoff, rng)
        if not frame.empty:
            sample_frames.append(frame)
        logging.getLogger(__name__).info(
            f"Snapshot {index}/{len(snapshots)} ({cutoff.date()}): {len(frame):,} samples"
        )
    if not sample_frames:
        raise ValueError("No customer-product training samples could be generated.")
    samples = pd.concat(sample_frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    samples[FEATURE_COLUMNS] = samples[FEATURE_COLUMNS].fillna(0)
    return samples


def _build_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=160,
        learning_rate=0.08,
        max_leaf_nodes=24,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )


def train_product_recommender() -> dict:
    """Evaluate on chronological holdout, refit on full history, and persist artifacts."""
    settings = get_settings()
    transactions = load_cleaned_transactions().sort_values("InvoiceDate").reset_index(drop=True)
    samples = create_samples(transactions)
    snapshot_dates = sorted(samples["snapshot"].unique())
    split_index = min(max(1, int(len(snapshot_dates) * 0.8)), len(snapshot_dates) - 1)
    test_start = pd.Timestamp(snapshot_dates[split_index])
    train_mask = samples["snapshot"] < test_start
    test_mask = ~train_mask

    X_train = samples.loc[train_mask, FEATURE_COLUMNS]
    y_train = samples.loc[train_mask, "target"].astype(int)
    w_train = samples.loc[train_mask, "sample_weight"]
    X_test = samples.loc[test_mask, FEATURE_COLUMNS]
    y_test = samples.loc[test_mask, "target"].astype(int)
    w_test = samples.loc[test_mask, "sample_weight"]
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Chronological split must contain both classes in train and test.")

    evaluation_model = _build_classifier()
    evaluation_model.fit(X_train, y_train, sample_weight=w_train)
    probability = evaluation_model.predict_proba(X_test)[:, 1]
    prediction = (probability >= 0.5).astype(int)

    metrics = {
        "model": "HistGradientBoostingClassifier",
        "forecast_horizon_days": HORIZON_DAYS,
        "min_customer_history_days": MIN_HISTORY_DAYS,
        "temporal_test_start": str(test_start.date()),
        "training_snapshots": int(samples.loc[train_mask, "snapshot"].nunique()),
        "testing_snapshots": int(samples.loc[test_mask, "snapshot"].nunique()),
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "weighted_training_positive_rate": float(np.average(y_train, weights=w_train)),
        "weighted_test_positive_rate": float(np.average(y_test, weights=w_test)),
        "accuracy": float(accuracy_score(y_test, prediction, sample_weight=w_test)),
        "precision": float(
            precision_score(y_test, prediction, sample_weight=w_test, zero_division=0)
        ),
        "recall": float(recall_score(y_test, prediction, sample_weight=w_test, zero_division=0)),
        "f1": float(f1_score(y_test, prediction, sample_weight=w_test, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability, sample_weight=w_test)),
        "confusion_matrix_weighted": confusion_matrix(
            y_test, prediction, sample_weight=w_test
        ).tolist(),
        "test_actual_future_purchases": int(y_test.sum()),
        "test_predictions_at_threshold": int(prediction.sum()),
        "feature_columns": FEATURE_COLUMNS,
        "negative_sampling": {
            "max_negatives_per_customer_snapshot": NEGATIVES_PER_CUSTOMER,
            "negative_sample_weights": "weighted by eligible non-purchase candidate count",
        },
    }

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    test_output = samples.loc[test_mask, ["CustomerID", "StockCode", "snapshot", "target"]].copy()
    test_output["probability"] = probability
    test_output["sample_weight"] = w_test.to_numpy()
    test_output.to_csv(settings.recommender_test_predictions_path, index=False)
    settings.recommender_metrics_path.write_text(json.dumps(metrics, indent=4))

    full_model = _build_classifier()
    full_model.fit(
        samples[FEATURE_COLUMNS],
        samples["target"].astype(int),
        sample_weight=samples["sample_weight"],
    )
    catalogue = load_product_catalogue()
    eligible_catalogue = (
        catalogue.loc[
            (catalogue["NumberOfInvoices"] >= 5)
            & catalogue["UnitPrice"].notna()
            & catalogue["StockCode"].notna(),
            "StockCode",
        ]
        .astype(str)
        .tolist()
    )
    artifact = {
        "model": full_model,
        "feature_columns": FEATURE_COLUMNS,
        "eligible_stock_codes": eligible_catalogue,
        "training_cutoff": str(transactions["InvoiceDate"].max()),
        "forecast_horizon_days": HORIZON_DAYS,
        "min_product_invoice_count": 5,
        "metrics": metrics,
    }
    with settings.recommender_model_path.open("wb") as file:
        pickle.dump(artifact, file)

    logging.getLogger(__name__).info(
        "%s %s", "Saved trained recommendation model:", settings.recommender_model_path
    )
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train_product_recommender()
