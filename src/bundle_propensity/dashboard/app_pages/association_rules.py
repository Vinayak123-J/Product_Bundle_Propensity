import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import fetch_rules, get_api_url

try:
    response = fetch_rules(limit=500)
except requests.HTTPError as error:
    if error.response is not None and error.response.status_code == 404:
        st.info("Run `python -m bundle_propensity.pipeline.run_all --steps association_rules`.")
        st.stop()
    st.error(f"API error at {get_api_url()}: {error}")
    st.stop()
except requests.RequestException as error:
    st.error(f"API unavailable at {get_api_url()}: {error}")
    st.stop()

rules = pd.DataFrame(response.get("rules", []))
if rules.empty:
    st.info("No association rules generated yet.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Rules", f"{len(rules):,}", border=True, height="stretch")
c2.metric("Maximum lift", f"{rules['lift'].max():.2f}", border=True, height="stretch")
c3.metric("Maximum confidence", f"{rules['confidence'].max():.1%}", border=True, height="stretch")

st.plotly_chart(
    px.scatter(
        rules,
        x="support",
        y="confidence",
        size="lift",
        color="lift",
        hover_data=["antecedents", "consequents"],
        color_continuous_scale="Turbo",
        title="Support vs confidence vs lift",
    ),
    width="stretch",
    alt="Association rules showing support, confidence, and lift",
)

antecedents = sorted(rules["antecedents"].dropna().unique().tolist())
selected_antecedents = st.multiselect(
    "Filter by products in the basket",
    antecedents,
    help="Select one or more matching product groups to narrow bundle recommendations.",
    key="rules_antecedents_filter",
)
visible_rules = (
    rules[rules["antecedents"].isin(selected_antecedents)]
    if selected_antecedents
    else rules
)
st.dataframe(
    visible_rules.head(100),
    width="stretch",
    hide_index=True,
    alt="Product bundle rules filtered by selected antecedents",
)
