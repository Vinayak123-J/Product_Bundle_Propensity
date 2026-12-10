import pandas as pd
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import (
    fetch_csv_bytes,
    fetch_prediction_history,
    get_api_url,
)

st.subheader("Prediction history")
try:
    body = fetch_prediction_history(limit=100)
    st.caption(f"MongoDB: {'Connected' if body['mongodb_connected'] else 'Unavailable'}")
    history_df = pd.DataFrame(body["history"])
    if not history_df.empty:
        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True,
            alt="Recent customer bundle propensity predictions",
        )
    else:
        st.info("No prediction history has been recorded.")
except requests.RequestException as error:
    st.error(f"Unable to read prediction history from {get_api_url()}: {error}")

st.subheader("CSV exports")
api_url = get_api_url()
with st.container(horizontal=True):
    st.link_button(
        "Download customer dataset",
        f"{api_url}/analytics/customer-data.csv",
        icon=":material/download:",
    )
    st.link_button(
        "Download test predictions",
        f"{api_url}/test-predictions.csv",
        icon=":material/download:",
    )
    st.link_button(
        "Download association rules",
        f"{api_url}/analytics/rules.csv",
        icon=":material/download:",
    )

try:
    history_csv = fetch_csv_bytes("/history.csv", timeout=10)
    st.download_button(
        "Download prediction history",
        history_csv,
        "prediction_history.csv",
        "text/csv",
        icon=":material/download:",
    )
except requests.RequestException as error:
    st.error(f"Unable to prepare prediction history CSV: {error}")
