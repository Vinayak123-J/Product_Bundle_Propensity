import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import fetch_features_payload, get_api_url

try:
    payload = fetch_features_payload(sample_limit=100)
except requests.RequestException as error:
    st.error(f"API unavailable at {get_api_url()}: {error}")
    st.stop()

if not payload.get("available"):
    st.info("Customer feature dataset unavailable. Run the customer feature pipeline step.")
    st.stop()

feature_cols = payload["numeric_columns"]
selected = st.selectbox("Feature", feature_cols, key="fe_feature_select")
all_df = pd.DataFrame(payload["all_rows"])
sample_df = pd.DataFrame(payload["sample_rows"])

fig = px.histogram(
    all_df,
    x=selected,
    color="bundle_purchased",
    barmode="overlay",
    opacity=0.65,
    color_discrete_map={0: "#6366f1", 1: "#ff4b4b"},
    title=f"{selected} by bundle outcome",
)
st.plotly_chart(
    fig,
    width="stretch",
    alt=f"Distribution of {selected} by future bundle purchase outcome",
)
st.dataframe(
    sample_df,
    width="stretch",
    hide_index=True,
    alt="Sample of engineered customer-level propensity features",
)
