import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import fetch_feature_importance, get_api_url

st.subheader("Mutual information feature selection & importance")

try:
    payload = fetch_feature_importance()
except requests.RequestException as error:
    st.error(f"API unavailable at {get_api_url()}: {error}")
    st.stop()

selection = payload.get("feature_selection", {})
if selection.get("selected_features"):
    st.pills(
        "Top features selected via mutual information",
        selection["selected_features"],
        default=selection["selected_features"],
        selection_mode="multi",
        disabled=True,
    )

importance_rows = payload.get("feature_importance", [])
if importance_rows:
    importance = pd.DataFrame(importance_rows).sort_values("importance", ascending=True)
    st.plotly_chart(
        px.bar(
            importance,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Viridis",
            title="Random Forest feature importance",
        ),
        width="stretch",
        alt="Features ranked by their Random Forest importance",
    )
    st.dataframe(
        pd.DataFrame(importance_rows),
        width="stretch",
        hide_index=True,
        alt="Random Forest feature importance values",
    )
else:
    st.info("Run `python -m bundle_propensity.pipeline.run_all --steps train_propensity`.")
