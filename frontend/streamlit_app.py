"""Multipage Streamlit dashboard entrypoint for Product Bundle Propensity AI."""

import streamlit as st

st.set_page_config(
    page_icon=":material/shopping_bag:",
    layout="wide",
)

st.session_state.setdefault("customer_intelligence_customer_id", None)

pages = {
    "Overview & data": [
        st.Page(
            "app_pages/overview.py",
            title="Executive overview",
            icon=":material/dashboard:",
            url_path="overview",
            default=True,
            help=(
                "High-level KPIs, target bundle rate, best classifier summary, and "
                "customer bundle outcome split."
            ),
        ),
        st.Page(
            "app_pages/eda.py",
            title="Dataset EDA",
            icon=":material/query_stats:",
            url_path="eda",
            help=(
                "Raw Online Retail II dimensions, unique customers and invoices, "
                "top-selling products, and country revenue."
            ),
        ),
        st.Page(
            "app_pages/missing_values.py",
            title="Missing values",
            icon=":material/find_in_page:",
            url_path="missing_values",
            help=(
                "Column-level missing value counts and percentages across the raw "
                "source dataset."
            ),
        ),
        st.Page(
            "app_pages/data_cleansing.py",
            title="Data cleansing",
            icon=":material/cleaning_services:",
            url_path="data_cleansing",
            help=(
                "Transaction filtering rules and counts of cancelled, duplicate, and "
                "invalid records removed."
            ),
        ),
    ],
    "Features & baskets": [
        st.Page(
            "app_pages/feature_engineering.py",
            title="Feature engineering",
            icon=":material/tune:",
            url_path="feature_engineering",
            help=(
                "Interactive distribution plots and sample records for engineered "
                "customer propensity features."
            ),
        ),
        st.Page(
            "app_pages/scaling_pca.py",
            title="Scaling & PCA",
            icon=":material/scatter_plot:",
            url_path="scaling_pca",
            help=(
                "Feature correlation heatmap and two-component PCA projection of "
                "standardized customer profiles."
            ),
        ),
        st.Page(
            "app_pages/feature_selection.py",
            title="Feature selection",
            icon=":material/checklist:",
            url_path="feature_selection",
            help=(
                "Mutual-information feature selection results and Random Forest "
                "feature importance rankings."
            ),
        ),
        st.Page(
            "app_pages/association_rules.py",
            title="Association rules",
            icon=":material/shopping_basket:",
            url_path="association_rules",
            help=(
                "Market-basket co-purchase rules with support, confidence, lift, and "
                "antecedent basket filters."
            ),
        ),
    ],
    "Models & evaluation": [
        st.Page(
            "app_pages/model_comparison.py",
            title="Model comparison",
            icon=":material/compare_arrows:",
            url_path="model_comparison",
            help=(
                "Compare Logistic Regression, Decision Tree, Random Forest, and "
                "XGBoost across classification metrics."
            ),
        ),
        st.Page(
            "app_pages/evaluation_metrics.py",
            title="Evaluation metrics",
            icon=":material/monitoring:",
            url_path="evaluation_metrics",
            help=(
                "Holdout accuracy, precision, recall, F1, ROC-AUC curve, confusion "
                "matrix, and recommender metrics."
            ),
        ),
    ],
    "Predictions & intelligence": [
        st.Page(
            "app_pages/propensity_prediction.py",
            title="Propensity prediction",
            icon=":material/bolt:",
            url_path="propensity_prediction",
            help=(
                "Score a customer profile in real time via the FastAPI propensity "
                "endpoint and log predictions."
            ),
        ),
        st.Page(
            "app_pages/history_downloads.py",
            title="History & downloads",
            icon=":material/history:",
            url_path="history_downloads",
            help=(
                "Inspect MongoDB prediction history and export customer features, "
                "test predictions, and association rules."
            ),
        ),
        st.Page(
            "app_pages/product_catalogue.py",
            title="Product catalogue",
            icon=":material/inventory_2:",
            url_path="product_catalogue",
            help=(
                "Browse, search, sort, and export the complete source StockCode "
                "product catalogue."
            ),
        ),
        st.Page(
            "app_pages/customer_intelligence.py",
            title="Customer intelligence",
            icon=":material/person_search:",
            url_path="customer_intelligence",
            help=(
                "Inspect individual customer purchase histories, spend trends, and "
                "personalized 30-day product predictions."
            ),
        ),
    ],
}

current_page = st.navigation(pages, position="sidebar")

st.sidebar.caption("Bundle Propensity AI")
st.title(current_page.title, icon=current_page.icon)
st.caption("Interactive analytics for customer bundle likelihood and cross-sell recommendations")

current_page.run()
