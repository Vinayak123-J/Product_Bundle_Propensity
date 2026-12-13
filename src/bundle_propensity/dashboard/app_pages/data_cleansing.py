import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import fetch_eda_report, get_api_url

st.subheader("Cleansing rules")
st.markdown(
    """
- Remove missing Customer ID, Invoice, StockCode, InvoiceDate, quantity, and price
- Remove cancelled invoices beginning with `C`
- Remove quantity or price values that are zero or negative
- Remove exact duplicate transaction lines
- Preserve repeated customer IDs and invoice numbers
- Aggregate products by Customer ID and Invoice for feature and bundle analysis
"""
)

try:
    eda = fetch_eda_report()
except requests.RequestException as error:
    st.error(f"API unavailable at {get_api_url()}: {error}")
    st.stop()

if eda:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Duplicate rows", f"{eda['duplicate_records']:,}", border=True, height="stretch")
    c2.metric(
        "Cancelled invoices", f"{eda['cancelled_invoice_records']:,}", border=True, height="stretch"
    )
    c3.metric(
        "Invalid quantity",
        f"{eda['negative_or_zero_quantity_records']:,}",
        border=True,
        height="stretch",
    )
    c4.metric("Invalid price", f"{eda['invalid_price_records']:,}", border=True, height="stretch")
