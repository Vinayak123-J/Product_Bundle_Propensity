"""Multipage Streamlit dashboard entrypoint for Product Bundle Propensity AI."""

import streamlit as st

st.set_page_config(
    page_icon=":material/shopping_bag:",
    layout="wide",
)

st.session_state.setdefault("customer_intelligence_customer_id", None)
st.session_state.setdefault("auth_token", None)
st.session_state.setdefault("auth_user", None)

is_authenticated = bool(st.session_state.get("auth_token"))
current_user = st.session_state.get("auth_user") or {}

if not is_authenticated:
    current_page = st.navigation(
        [
            st.Page(
                "app_pages/login.py",
                title="Sign in",
                icon=":material/login:",
                url_path="login",
                default=True,
                help="Sign in with your username and password to access Bundle Store and Analytics.",
            )
        ],
        position="sidebar",
    )
    st.sidebar.caption("Bundle Propensity AI")
    st.title(current_page.title, icon=current_page.icon)
    current_page.run()
else:
    bundle_pages = [
        st.Page(
            "app_pages/bundle_store.py",
            title="Bundle Store",
            icon=":material/storefront:",
            url_path="bundle_store",
            default=True,
            help=(
                "Browse saved bundles with search, status and discount filters, pricing, "
                "and full supporting evidence."
            ),
        ),
        st.Page(
            "app_pages/create_bundle.py",
            title="Create Bundle",
            icon=":material/add_shopping_cart:",
            url_path="create_bundle",
            help=(
                "Pick a customer or product, review model/rule-backed bundle suggestions, "
                "set a discount, and save a draft."
            ),
        ),
        st.Page(
            "app_pages/decision_engine.py",
            title="Decision Engine",
            icon=":material/psychology:",
            url_path="decision_engine",
            help=(
                "Decide offer vs. no-offer per customer, inspect real evidence, view "
                "zero-leakage backtest proof, and simulate profit."
            ),
        ),
        st.Page(
            "app_pages/assistant.py",
            title="Assistant",
            icon=":material/smart_toy:",
            url_path="assistant",
            help=(
                "Chat with the read-only bundle assistant grounded in real customer "
                "history, rules, model scores, and the Bundle Store."
            ),
        ),
    ]
    if current_user.get("role") == "admin":
        bundle_pages.append(
            st.Page(
                "app_pages/manage_bundles.py",
                title="Manage Bundles",
                icon=":material/admin_panel_settings:",
                url_path="manage_bundles",
                help="Admin workspace to edit, approve, archive, and export saved bundles.",
            )
        )

    analytics_pages = [
        st.Page(
            "app_pages/overview.py",
            title="Executive overview",
            icon=":material/dashboard:",
            url_path="overview",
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
    ]

    pages = {
        "Bundles": bundle_pages,
        "Analytics": analytics_pages,
    }
    current_page = st.navigation(pages, position="sidebar")

    with st.sidebar:
        st.caption(f"Signed in as **{current_user.get('username', 'user')}** ({current_user.get('role', 'viewer')})")
        if st.button("Sign out", icon=":material/logout:", key="sidebar_signout"):
            st.session_state["auth_token"] = None
            st.session_state["auth_user"] = None
            st.rerun()

    st.title(current_page.title, icon=current_page.icon)
    st.caption("Product Bundle Store, Decision Engine, and Retail Analytics")
    current_page.run()
