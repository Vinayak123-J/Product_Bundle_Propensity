import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import fetch_model_comparison, get_api_url

try:
    comparison = fetch_model_comparison()
except requests.RequestException as error:
    st.error(f"API unavailable at {get_api_url()}: {error}")
    st.stop()

if not comparison:
    st.info("Run `python -m bundle_propensity.pipeline.run_all --steps train_propensity`.")
    st.stop()

comp = pd.DataFrame(comparison).T.reset_index(names="Model")
st.dataframe(
    comp,
    width="stretch",
    hide_index=True,
    alt="Classification metrics compared across trained models",
)

metric = st.segmented_control(
    "Metric",
    ["accuracy", "precision", "recall", "f1", "roc_auc"],
    default="roc_auc",
    required=True,
    key="comparison_metric",
)
st.plotly_chart(
    px.bar(
        comp,
        x="Model",
        y=metric,
        color="Model",
        title=f"Model comparison — {metric.upper()}",
    ),
    width="stretch",
    alt=f"{metric.upper()} results by classification model",
)
