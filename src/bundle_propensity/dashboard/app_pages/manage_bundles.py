import pandas as pd
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import (
    approve_bundle,
    archive_bundle,
    export_bundles_csv,
    extract_api_error,
    fetch_bundle_detail,
    fetch_bundles,
    get_api_url,
    update_bundle,
)

token = st.session_state.get("auth_token", "")
user = st.session_state.get("auth_user") or {}

if user.get("role") != "admin":
    st.error("Admin access is required to edit, approve, or archive bundles.")
    st.stop()

st.caption(
    "Edit draft or approved bundles, publish offers to the store, archive old ones, and export CSV."
)

with st.container(border=True):
    f1, f2, f3 = st.columns([2, 2, 1.5], vertical_alignment="bottom")
    with f1:
        search = st.text_input(
            "Search bundles",
            placeholder="Filter by name or StockCode",
            key="manage_search",
        )
    with f2:
        status_filter = st.segmented_control(
            "Status",
            ["all", "draft", "approved", "archived"],
            default="all",
            required=True,
            key="manage_status",
        )
    with f3:
        try:
            csv_bytes = export_bundles_csv(token, status=status_filter, search=search)
            st.download_button(
                "Export CSV",
                data=csv_bytes,
                file_name="bundles_export.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        except requests.RequestException as error:
            st.error(extract_api_error(error))

try:
    with st.spinner("Loading bundles..."):
        listing = fetch_bundles(token, status=status_filter, search=search, limit=200)
except requests.RequestException as error:
    st.error(f"Could not load bundles from {get_api_url()}: {extract_api_error(error)}")
    st.stop()

bundles = listing.get("bundles", [])
if not bundles:
    st.info("No bundles found for this filter.")
    st.stop()

summary_df = pd.DataFrame(
    [
        {
            "ID": b["bundle_id"],
            "Name": b["name"],
            "Status": b["status"],
            "Products": ", ".join(b["product_codes"]),
            "Price": b["bundle_price"],
            "Discount %": b["discount_pct"],
            "Offer Price": b["discounted_price"],
            "Updated": str(b["updated_at"])[:19].replace("T", " "),
        }
        for b in bundles
    ]
)
st.dataframe(
    summary_df,
    width="stretch",
    hide_index=True,
    alt="Bundle Store inventory with status, pricing, and update timestamps",
)

bundle_ids = [b["bundle_id"] for b in bundles]
label_map = {b["bundle_id"]: f"{b['name']} [{b['status']}] ({b['bundle_id']})" for b in bundles}
selected_id = st.selectbox(
    "Select bundle to manage",
    bundle_ids,
    format_func=lambda bid: label_map.get(bid, bid),
    key="manage_selected_bundle_id",
)

try:
    detail = fetch_bundle_detail(token, selected_id)
except requests.RequestException as error:
    st.error(f"Could not load bundle detail: {extract_api_error(error)}")
    st.stop()

bundle = detail["bundle"]
events = detail.get("events", [])

with st.container(border=True):
    st.subheader(f"{bundle['name']} ({bundle['status'].title()})")
    with st.container(horizontal=True):
        if st.button(
            "Approve bundle",
            type="primary",
            icon=":material/check_circle:",
            disabled=(bundle["status"] == "approved"),
            key=f"approve_{selected_id}",
        ):
            try:
                approve_bundle(token, selected_id)
                st.success("Bundle approved.")
                st.rerun()
            except requests.RequestException as error:
                st.error(extract_api_error(error))

        if st.button(
            "Archive bundle",
            icon=":material/archive:",
            disabled=(bundle["status"] == "archived"),
            key=f"archive_{selected_id}",
        ):
            try:
                archive_bundle(token, selected_id)
                st.success("Bundle archived.")
                st.rerun()
            except requests.RequestException as error:
                st.error(extract_api_error(error))

    with st.form(f"edit_bundle_form_{selected_id}", border=False):
        new_name = st.text_input("Bundle name", value=bundle["name"], max_chars=120)
        new_desc = st.text_area("Description", value=bundle["description"], max_chars=1000)
        new_discount = st.number_input(
            "Discount (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(bundle["discount_pct"]),
            step=1.0,
        )
        save_edits = st.form_submit_button("Save changes", icon=":material/edit:")

    if save_edits:
        try:
            update_bundle(
                token,
                selected_id,
                {
                    "name": new_name.strip(),
                    "description": new_desc.strip(),
                    "discount_pct": float(new_discount),
                },
            )
            st.success("Bundle updated.")
            st.rerun()
        except requests.RequestException as error:
            st.error(extract_api_error(error))

if events:
    st.subheader("Change history")
    events_df = pd.DataFrame(
        [
            {
                "Timestamp": str(e.get("timestamp", ""))[:19].replace("T", " "),
                "Action": e.get("action", ""),
                "Actor": e.get("actor", ""),
                "Changes": str(e.get("changes", {})),
            }
            for e in events
        ]
    )
    st.dataframe(
        events_df,
        width="stretch",
        hide_index=True,
        alt="Audit events showing who modified, approved, or archived this bundle",
    )
