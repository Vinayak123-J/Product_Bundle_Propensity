"""Train and evaluate customer bundle propensity classification models."""

from __future__ import annotations

import json
import logging
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from bundle_propensity.config import get_settings
from bundle_propensity.pipeline.data.loader import load_customer_features

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


def train_propensity_models() -> dict:
    """Train candidate classifiers on a temporal split and save best model + reports."""
    settings = get_settings()
    df = load_customer_features()
    if "observation_end" not in df.columns:
        raise ValueError(
            "Temporal split metadata is missing. "
            "Run `python -m bundle_propensity.pipeline.run_all --steps customer_features` first."
        )

    observation_dates = pd.to_datetime(df["observation_end"], errors="coerce")
    temporal_cutoff = observation_dates.quantile(0.80)
    train_mask = observation_dates < temporal_cutoff
    test_mask = ~train_mask

    X = df.drop(
        columns=["CustomerID", "bundle_purchased", "observation_end"],
        errors="ignore",
    ).apply(pd.to_numeric, errors="coerce")
    y = df["bundle_purchased"].astype(int)
    X_train, X_test = X.loc[train_mask], X.loc[test_mask]
    y_train, y_test = y.loc[train_mask], y.loc[test_mask]

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Temporal split produced fewer than two target classes.")

    models = {
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=12,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=6,
                        learning_rate=0.05,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    results = {}
    fitted = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        probability = pipeline.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": float(accuracy_score(y_test, prediction)),
            "precision": float(precision_score(y_test, prediction, zero_division=0)),
            "recall": float(recall_score(y_test, prediction, zero_division=0)),
            "f1": float(f1_score(y_test, prediction, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probability)),
        }
        results[name] = metrics
        fitted[name] = pipeline

    best_name = (
        "Random Forest"
        if "Random Forest" in fitted
        else max(results, key=lambda name: results[name]["roc_auc"])
    )
    best_model = fitted[best_name]

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    with settings.propensity_model_path.open("wb") as file:
        pickle.dump(best_model, file)

    settings.model_comparison_path.write_text(json.dumps(results, indent=4))
    settings.model_metrics_path.write_text(
        json.dumps(
            {
                "best_model": best_name,
                "training_rows": len(X_train),
                "testing_rows": len(X_test),
                "temporal_cutoff": str(temporal_cutoff.date()),
                "features": X.columns.tolist(),
                **results[best_name],
            },
            indent=4,
        )
    )

    best_predictions = best_model.predict(X_test)
    best_probability = best_model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, best_predictions)
    fpr, tpr, _ = roc_curve(y_test, best_probability)
    pd.DataFrame({"false_positive_rate": fpr, "true_positive_rate": tpr}).to_csv(
        settings.roc_curve_path, index=False
    )
    pd.DataFrame({"actual": y_test, "probability": best_probability}).to_csv(
        settings.test_predictions_path, index=False
    )
    settings.confusion_matrix_path.write_text(
        json.dumps({"labels": [0, 1], "matrix": cm.tolist()}, indent=4)
    )

    classifier = best_model.named_steps.get("model")
    if hasattr(classifier, "feature_importances_"):
        pd.DataFrame(
            {"feature": X.columns, "importance": classifier.feature_importances_}
        ).sort_values("importance", ascending=False).to_csv(
            settings.feature_importance_path, index=False
        )

    logging.getLogger(__name__).info("%s %s", "Best propensity model:", best_name)
    logging.getLogger(__name__).info("%s %s", "Saved model:", settings.propensity_model_path)
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train_propensity_models()
