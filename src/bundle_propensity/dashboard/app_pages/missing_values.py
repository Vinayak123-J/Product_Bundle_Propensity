import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import fetch_eda_report, get_api_url

try:
    eda = fetch_eda_report()
except requests.RequestException as error:
    st.error(f"API unavailable at {get_api_url()}: {error}")
    st.stop()

if not eda:
    st.info("EDA report unavailable. Run the EDA pipeline step first.")
    st.stop()

missing = pd.DataFrame(eda["missing_values"].items(), columns=["Column", "Missing Values"])
missing["Missing %"] = missing["Missing Values"] / eda["shape"][0] * 100

st.plotly_chart(
    px.bar(
        missing,
        x="Missing %",
        y="Column",
        orientation="h",
        color="Missing %",
        color_continuous_scale="Reds",
        title="Missing values by raw dataset column",
    ),
    width="stretch",
    alt="Percentage of missing values for each raw data column",
)
st.dataframe(
    missing,
    width="stretch",
    hide_index=True,
    alt="Counts and percentages of missing values by source column",
)
