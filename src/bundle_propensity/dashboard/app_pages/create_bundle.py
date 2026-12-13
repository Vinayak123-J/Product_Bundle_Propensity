import pandas as pd
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import (
    create_bundle,
    extract_api_error,
    fetch_customer_ids,
    fetch_products,
    generate_bundle_suggestions,
    get_api_url,
)

token = st.session_state.get("auth_token", "")

st.caption(
    "Generate data-backed bundle suggestions from a customer or product, review the real evidence, "
    "and save a draft to the Bundle Store."
)

st.session_state.setdefault("create_bundle_result", None)
st.session_state.setdefault("create_bundle_selected_idx", 0)

with st.container(border=True):
    mode = st.segmented_control(
        "How would you like to generate suggestions?",
        ["By customer", "By product", "Top rule bundles"],
        default="By customer",
        required=True,
        key="create_bundle_mode",
    )

    selected_customer_id = None
    selected_stock_code = None

    if mode == "By customer":
        c_search_col, c_pick_col = st.columns([1, 2])
        with c_search_col:
            cust_search = st.text_input(
                "Filter Customer ID",
                placeholder="e.g. 17841",
                key="create_cust_search",
            )
        try:
            cust_ids = fetch_customer_ids(cust_search, limit=200)["customer_ids"]
        except requests.RequestException as error:
            st.error(f"Could not load customers from {get_api_url()}: {error}")
            st.stop()
        with c_pick_col:
            if cust_ids:
                selected_customer_id = st.selectbox(
                    "Customer",
                    cust_ids,
                    format_func=lambda v: f"Customer {v}",
                    key="create_cust_select",
                )
            else:
                st.warning("No matching customers found.")

    elif mode == "By product":
        p_search_col, p_pick_col = st.columns([1, 2])
        with p_search_col:
            prod_search = st.text_input(
                "Search product name or StockCode",
                placeholder="e.g. REGENCY or 22698",
                key="create_prod_search",
            )
        try:
            prod_page = fetch_products(prod_search, "popularity", 1, 50)
        except requests.RequestException as error:
            st.error(f"Could not load products from {get_api_url()}: {error}")
            st.stop()
        products = prod_page.get("products", [])
        with p_pick_col:
            if products:
                options = [str(p["StockCode"]) for p in products]
                label_map = {
                    str(p["StockCode"]): f"{p['StockCode']} — {p['Description']}" for p in products
                }
                selected_stock_code = st.selectbox(
                    "Product",
                    options,
                    format_func=lambda code: label_map.get(code, code),
                    key="create_prod_select",
                )
            else:
                st.warning("No matching products found.")

    if st.button("Generate suggestions", type="primary", icon=":material/add_shopping_cart:"):
        try:
            with st.spinner("Evaluating rules and trained models..."):
                res = generate_bundle_suggestions(
                    token,
                    customer_id=selected_customer_id if mode == "By customer" else None,
                    stock_code=selected_stock_code if mode == "By product" else None,
                    limit=5,
                )
            st.session_state["create_bundle_result"] = res
            st.session_state["create_bundle_selected_idx"] = 0
        except requests.HTTPError as error:
            st.error(extract_api_error(error))
        except requests.RequestException as error:
            st.error(f"API unavailable at {get_api_url()}: {error}")

result = st.session_state.get("create_bundle_result")
if result is None:
    st.info("Pick a customer, product, or top rule option above and click 'Generate suggestions'.")
    st.stop()

suggestions = result.get("suggestions", [])
if not suggestions:
    st.warning(result.get("message", "No bundle suggestions met the evidence criteria."))
    for warn in result.get("warnings", []):
        st.caption(f"• {warn}")
    st.stop()

st.success(result.get("message", "Generated bundle suggestions."))

if len(suggestions) > 1:
    idx = st.selectbox(
        "Select a suggestion to review and save",
        list(range(len(suggestions))),
        format_func=lambda i: f"{suggestions[i]['name']} (${suggestions[i]['bundle_price']:.2f})",
        key="create_bundle_selected_idx",
    )
else:
    idx = 0

chosen = suggestions[idx]
ev = chosen.get("evidence") or {}

with st.container(border=True):
    st.subheader("Suggestion evidence")
    items_df = pd.DataFrame(
        {
            "StockCode": chosen["product_codes"],
            "Product name": chosen["product_names"],
        }
    )
    st.dataframe(
        items_df,
        width="stretch",
        hide_index=True,
        alt="Products proposed in the selected bundle suggestion",
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Catalogue price", f"${chosen['bundle_price']:.2f}", border=True, height="stretch")
    m2.metric(
        "Support",
        f"{ev['support']:.2%}" if ev.get("support") is not None else "N/A",
        border=True,
        height="stretch",
    )
    m3.metric(
        "Confidence",
        f"{ev['confidence']:.1%}" if ev.get("confidence") is not None else "N/A",
        border=True,
        height="stretch",
    )
    m4.metric(
        "Lift",
        f"{ev['lift']:.2f}" if ev.get("lift") is not None else "N/A",
        border=True,
        height="stretch",
    )
    m5.metric(
        "Model score",
        f"{ev['model_score']:.1%}" if ev.get("model_score") is not None else "N/A",
        border=True,
        height="stretch",
    )

with st.form("save_bundle_form", border=True):
    st.subheader("Save as draft bundle")
    bundle_name = st.text_input("Bundle name", value=chosen["name"], max_chars=120)
    bundle_desc = st.text_area("Description", value=chosen["description"], max_chars=1000)
    discount_pct = st.number_input(
        "Discount (%)",
        min_value=0.0,
        max_value=100.0,
        value=10.0,
        step=1.0,
    )
    preview_price = round(chosen["bundle_price"] * (1.0 - discount_pct / 100.0), 2)
    st.caption(
        f"Base catalogue price: ${chosen['bundle_price']:.2f} · "
        f"Discounted preview: ${preview_price:.2f}"
    )
    save_clicked = st.form_submit_button(
        "Save draft bundle",
        type="primary",
        icon=":material/save:",
    )

if save_clicked:
    payload = {
        "name": bundle_name.strip(),
        "product_codes": chosen["product_codes"],
        "description": bundle_desc.strip(),
        "discount_pct": float(discount_pct),
        "evidence": ev,
        "source_customer_id": ev.get("source_customer_id"),
    }
    try:
        with st.spinner("Saving bundle to MongoDB..."):
            saved = create_bundle(token, payload)
        st.success(
            f"Saved draft bundle '{saved['name']}' (ID: {saved['bundle_id']}) "
            f"at ${saved['discounted_price']:.2f}."
        )
    except requests.HTTPError as error:
        if error.response is not None and error.response.status_code == 409:
            st.warning(extract_api_error(error))
        else:
            st.error(extract_api_error(error))
    except requests.RequestException as error:
        st.error(f"API unavailable at {get_api_url()}: {error}")
