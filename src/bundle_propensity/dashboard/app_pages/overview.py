import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import fetch_overview, get_api_url

try:
    overview = fetch_overview()
except requests.RequestException as error:
    st.error(f"API unavailable at {get_api_url()}: {error}")
    st.stop()

metrics = overview.get("metrics", {})
records = overview.get("customer_records", 0)
rate = overview.get("bundle_target_rate", 0.0)
counts = overview.get("bundle_counts", {})

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customer records", f"{records:,}", border=True, height="stretch")
c2.metric("Bundle target rate", f"{rate * 100:.1f}%", border=True, height="stretch")
c3.metric("Best model", metrics.get("best_model", "Not trained"), border=True, height="stretch")
c4.metric("ROC-AUC", f"{metrics.get('roc_auc', 0.0):.4f}", border=True, height="stretch")

if records > 0:
    counts_df = pd.DataFrame(
        {
            "Outcome": ["No Bundle", "Bundle"],
            "Customers": [counts.get("No Bundle", 0), counts.get("Bundle", 0)],
        }
    )
    fig = px.pie(
        counts_df,
        values="Customers",
        names="Outcome",
        hole=0.58,
        color="Outcome",
        color_discrete_map={"No Bundle": "#6366f1", "Bundle": "#ff4b4b"},
        title="Customer bundle outcome",
    )
    fig.update_layout(height=420)
    st.plotly_chart(
        fig,
        width="stretch",
        alt="Customers split between bundle purchasers and non-purchasers",
    )
else:
    st.info("Customer dataset unavailable. Run the ML pipeline to generate features and models.")
