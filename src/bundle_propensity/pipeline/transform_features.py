"""Feature scaling, mutual-information selection, and PCA projections."""

from __future__ import annotations

import json
import logging
import pickle

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from bundle_propensity.config import get_settings
from bundle_propensity.pipeline.data.loader import load_customer_features


def transform_features() -> dict:
    """Fit scalers, SelectKBest, and 2D PCA on customer features and write outputs."""
    settings = get_settings()
    df = load_customer_features()
    target = "bundle_purchased"
    X = (
        df.drop(columns=["CustomerID", target, "observation_end"], errors="ignore")
        .apply(pd.to_numeric, errors="coerce")
        .replace([float("inf"), float("-inf")], float("nan"))
    )
    X = X.fillna(X.median(numeric_only=True))
    y = df[target].astype(int)

    standard = StandardScaler()
    X_standard = pd.DataFrame(standard.fit_transform(X), columns=X.columns)

    minimum = MinMaxScaler()
    X_minmax = pd.DataFrame(minimum.fit_transform(X), columns=X.columns)

    k = min(5, X.shape[1])
    selector = SelectKBest(mutual_info_classif, k=k)
    selector.fit(X_standard, y)
    selected = X.columns[selector.get_support()].tolist()

    pca = PCA(n_components=min(2, X.shape[1]))
    reduced = pca.fit_transform(X_standard)

    settings.transformed_customer_features_path.parent.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    transformed = X_standard.copy()
    transformed[target] = y
    transformed.to_csv(settings.transformed_customer_features_path, index=False)
    X_minmax.to_csv(settings.minmax_customer_features_path, index=False)
    pd.DataFrame(reduced, columns=[f"PC{i + 1}" for i in range(reduced.shape[1])]).to_csv(
        settings.pca_components_path, index=False
    )

    with settings.feature_scalers_path.open("wb") as file:
        pickle.dump({"standard_scaler": standard, "minmax_scaler": minimum}, file)

    settings.pca_report_path.write_text(
        json.dumps(
            {
                "n_components": pca.n_components,
                "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                "cumulative_explained_variance": float(pca.explained_variance_ratio_.sum()),
            },
            indent=4,
        )
    )
    settings.feature_selection_path.write_text(
        json.dumps(
            {"method": "mutual_information", "selected_features": selected},
            indent=4,
        )
    )

    logging.getLogger(__name__).info("%s %s", "Mutual Information selected features:", selected)
    logging.getLogger(__name__).info(
        "%s %s", "Saved transformed data:", settings.transformed_customer_features_path
    )
    return {
        "selected_features": selected,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "cumulative_variance": float(pca.explained_variance_ratio_.sum()),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    transform_features()
