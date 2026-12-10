import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import fetch_pca_data, get_api_url

st.subheader("StandardScaler, MinMaxScaler, and PCA")

try:
    data = fetch_pca_data()
except requests.RequestException as error:
    st.error(f"API unavailable at {get_api_url()}: {error}")
    st.stop()

correlation = data.get("correlation", {})
if correlation and correlation.get("columns"):
    corr_df = pd.DataFrame(
        correlation["values"],
        index=correlation["columns"],
        columns=correlation["columns"],
    )
    st.plotly_chart(
        px.imshow(
            corr_df,
            text_auto=".2f",
            aspect="auto",
            title="Customer feature correlation",
        ),
        width="stretch",
        alt="Correlation strengths between engineered customer features",
    )

pca_rows = data.get("pca_components", [])
pca_report = data.get("pca_report", {})
if pca_rows:
    if pca_report:
        st.caption(
            "Cumulative explained variance (2 components): "
            f"{pca_report.get('cumulative_explained_variance', 0.0):.2%}"
        )
    pca_df = pd.DataFrame(pca_rows)
    st.plotly_chart(
        px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            title="PCA projection (2 principal components)",
        ),
        width="stretch",
        alt="Customer records projected onto the first two principal components",
    )
else:
    st.info("Run `python -m bundle_propensity.pipeline.run_all --steps transform_features`.")
