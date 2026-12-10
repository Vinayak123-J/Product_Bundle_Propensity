import plotly.express as px
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import fetch_overview, get_api_url, post_prediction

defaults: dict[str, float] = {}
try:
    defaults = fetch_overview().get("feature_defaults", {})
except requests.RequestException:
    defaults = {}

with st.form("propensity_prediction_form", border=True):
    left, right = st.columns(2)
    with left:
        total_orders = st.number_input(
            "Total orders", 0, 1000, int(defaults.get("total_orders", 8))
        )
        total_spend = st.number_input(
            "Total spend", 0.0, 10_000_000.0, float(defaults.get("total_spend", 2500.0))
        )
        total_quantity = st.number_input(
            "Total quantity", 0, 100_000, int(defaults.get("total_quantity", 100))
        )
        unique_products = st.number_input(
            "Unique products", 0, 10_000, int(defaults.get("unique_products", 30))
        )
    with right:
        avg_order = st.number_input(
            "Average order value", 0.0, 100_000.0, float(defaults.get("avg_order_value", 300.0))
        )
        avg_items = st.number_input(
            "Average items per order",
            0.0,
            10_000.0,
            float(defaults.get("avg_items_per_order", 15.0)),
        )
        days = st.number_input(
            "Days since last order", 0, 3650, int(defaults.get("days_since_last_order", 30))
        )
        frequency = st.number_input(
            "Purchase frequency", 0.0, 100.0, float(defaults.get("purchase_frequency", 0.2))
        )
    submitted = st.form_submit_button(
        "Predict bundle propensity",
        type="primary",
        icon=":material/bolt:",
    )

if submitted:
    payload = {
        "total_orders": total_orders,
        "total_spend": total_spend,
        "total_quantity": total_quantity,
        "unique_products": unique_products,
        "avg_order_value": avg_order,
        "avg_items_per_order": avg_items,
        "days_since_last_order": days,
        "purchase_frequency": frequency,
    }
    try:
        result = post_prediction(payload)
        st.metric("Bundle propensity", result["percentage"], border=True)
        st.success(result["recommendation"])
        gauge = px.pie(
            values=[result["propensity_score"], 1 - result["propensity_score"]],
            names=["Propensity", "Remaining"],
            hole=0.72,
            color_discrete_sequence=["#ff4b4b", "#e5e7eb"],
        )
        gauge.update_layout(showlegend=False, height=300)
        st.plotly_chart(
            gauge,
            width="stretch",
            alt="Predicted customer likelihood to purchase a product bundle",
        )
    except requests.RequestException as error:
        st.error(f"API unavailable at {get_api_url()}: {error}")
