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
    st.info(
        "Run `python -m bundle_propensity.pipeline.run_all --steps eda` to create the EDA report."
    )
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Raw rows", f"{eda['shape'][0]:,}", border=True, height="stretch")
c2.metric("Columns", eda["shape"][1], border=True, height="stretch")
c3.metric("Customers", f"{eda['unique_customers']:,}", border=True, height="stretch")
c4.metric("Invoices", f"{eda['unique_invoices']:,}", border=True, height="stretch")

top = pd.DataFrame(eda["top_selling_products"].items(), columns=["StockCode", "Quantity"])
st.plotly_chart(
    px.bar(
        top.sort_values("Quantity"),
        x="Quantity",
        y="StockCode",
        orientation="h",
        color="Quantity",
        color_continuous_scale=["#6366f1", "#ff4b4b"],
        title="Top-selling products",
    ),
    width="stretch",
    alt="Highest-volume products ranked by units sold",
)

countries = pd.DataFrame(eda["country_wise_sales"].items(), columns=["Country", "Revenue"])
st.plotly_chart(
    px.bar(
        countries.sort_values("Revenue"),
        x="Revenue",
        y="Country",
        orientation="h",
        color="Revenue",
        color_continuous_scale=["#14b8a6", "#f59e0b"],
        title="Country-wise revenue",
    ),
    width="stretch",
    alt="Revenue contribution by country",
)
