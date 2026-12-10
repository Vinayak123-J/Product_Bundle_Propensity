import pandas as pd
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import fetch_products, get_api_url

st.subheader("Complete product catalogue")
st.caption(
    "Products are sourced from every StockCode in the original Online Retail II "
    "workbook. Sales metrics use cleaned, valid transactions. The source has no "
    "reliable category field, so no categories are inferred."
)

with st.container(border=True):
    search_col, sort_col, size_col = st.columns([2, 1, 1])
    with search_col:
        product_search = st.text_input(
            "Search product name or StockCode",
            key="catalogue_search",
        )
    with sort_col:
        sort_choice = st.selectbox(
            "Sort products by",
            ["popularity", "revenue", "price", "description"],
            format_func=lambda value: {
                "popularity": "Popularity (quantity sold)",
                "revenue": "Total revenue",
                "price": "Unit price",
                "description": "Product name",
            }[value],
            key="catalogue_sort",
        )
    with size_col:
        page_size = st.selectbox(
            "Rows per page",
            [25, 50, 100, 250],
            index=1,
            key="catalogue_page_size",
        )

try:
    catalogue_page = fetch_products(product_search, sort_choice, 1, page_size)
    total_pages = max(catalogue_page["total_pages"], 1)
    page_number = st.number_input(
        "Catalogue page",
        min_value=1,
        max_value=total_pages,
        value=1,
        step=1,
        key="catalogue_page_number",
    )
    st.metric(
        "Unique products in source catalogue",
        f"{catalogue_page['total_products']:,}",
        border=True,
    )
    st.caption(
        f"{catalogue_page['filtered_products']:,} matching products · "
        f"Page {int(page_number)} of {total_pages}"
    )
    if int(page_number) != 1:
        catalogue_page = fetch_products(
            product_search, sort_choice, int(page_number), page_size
        )

    products_df = pd.DataFrame(catalogue_page["products"])
    if products_df.empty:
        st.info("No products match this search.")
    else:
        st.dataframe(
            products_df,
            width="stretch",
            hide_index=True,
            alt="Paginated catalogue with sales, revenue, price, invoice, and customer totals",
            column_config={
                "StockCode": st.column_config.TextColumn("StockCode"),
                "Description": st.column_config.TextColumn("Product description"),
                "UnitPrice": st.column_config.NumberColumn("Unit price", format="$%.2f"),
                "TotalQuantitySold": st.column_config.NumberColumn("Quantity sold", format="%d"),
                "NumberOfInvoices": st.column_config.NumberColumn("Invoices", format="%d"),
                "NumberOfUniqueCustomers": st.column_config.NumberColumn("Customers", format="%d"),
                "TotalRevenue": st.column_config.NumberColumn("Revenue", format="$%.2f"),
            },
        )
    st.link_button(
        "Export complete product catalogue (CSV)",
        f"{get_api_url()}/products/export.csv",
        icon=":material/download:",
    )
except requests.RequestException as error:
    st.error(f"Product catalogue API unavailable at {get_api_url()}: {error}")
