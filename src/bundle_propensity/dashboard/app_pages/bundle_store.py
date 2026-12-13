import pandas as pd
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import (
    extract_api_error,
    fetch_bundle_detail,
    fetch_bundles,
    get_api_url,
)

token = st.session_state.get("auth_token", "")

st.caption(
    "Browse saved product bundles, check pricing, and inspect the real evidence behind each offer."
)


@st.dialog("Bundle details & evidence", width="large")
def show_bundle_dialog(bundle_id: str) -> None:
    try:
        with st.spinner("Loading bundle details..."):
            detail = fetch_bundle_detail(token, bundle_id)
    except requests.RequestException as error:
        st.error(f"Could not load bundle details: {extract_api_error(error)}")
        return

    bundle = detail["bundle"]
    events = detail.get("events", [])
    st.subheader(bundle["name"])
    st.caption(f"Status: {bundle['status'].title()} · Created by {bundle['created_by']}")
    st.write(bundle["description"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Catalogue price", f"${bundle['bundle_price']:.2f}", border=True, height="stretch")
    m2.metric("Discount", f"{bundle['discount_pct']:.1f}%", border=True, height="stretch")
    m3.metric("Offer price", f"${bundle['discounted_price']:.2f}", border=True, height="stretch")

    items_df = pd.DataFrame(
        {
            "StockCode": bundle["product_codes"],
            "Product name": bundle["product_names"],
        }
    )
    st.dataframe(
        items_df,
        width="stretch",
        hide_index=True,
        alt="Products included in this bundle",
    )

    ev = bundle.get("evidence") or {}
    st.markdown("**Supporting evidence**")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric(
        "Support",
        f"{ev['support']:.2%}" if ev.get("support") is not None else "N/A",
        border=True,
        height="stretch",
    )
    e2.metric(
        "Confidence",
        f"{ev['confidence']:.1%}" if ev.get("confidence") is not None else "N/A",
        border=True,
        height="stretch",
    )
    e3.metric(
        "Lift",
        f"{ev['lift']:.2f}" if ev.get("lift") is not None else "N/A",
        border=True,
        height="stretch",
    )
    e4.metric(
        "Model score",
        f"{ev['model_score']:.1%}" if ev.get("model_score") is not None else "N/A",
        border=True,
        height="stretch",
    )
    if ev.get("source_customer_id"):
        st.caption(f"Generated for Customer {ev['source_customer_id']}")

    if events:
        st.markdown("**Activity log**")
        events_df = pd.DataFrame(
            [
                {
                    "When": str(e.get("timestamp", ""))[:19].replace("T", " "),
                    "Action": e.get("action", ""),
                    "Who": e.get("actor", ""),
                    "Changes": str(e.get("changes", {})),
                }
                for e in events
            ]
        )
        st.dataframe(
            events_df,
            width="stretch",
            hide_index=True,
            alt="Audit log of bundle changes and approvals",
        )


with st.container(border=True):
    search_col, status_col, discount_col = st.columns([2, 2, 1.5])
    with search_col:
        search = st.text_input(
            "Search bundles",
            placeholder="Search by bundle name, StockCode, or product",
            key="store_search",
        )
    with status_col:
        status_filter = st.segmented_control(
            "Status",
            ["approved", "draft", "all", "archived"],
            default="approved",
            required=True,
            key="store_status",
        )
    with discount_col:
        discount_range = st.slider(
            "Discount range (%)",
            min_value=0,
            max_value=100,
            value=(0, 100),
            key="store_discount_range",
        )

try:
    with st.spinner("Loading bundles..."):
        response = fetch_bundles(
            token,
            status=status_filter,
            search=search,
            min_discount=float(discount_range[0]),
            max_discount=float(discount_range[1]),
            limit=100,
        )
except requests.HTTPError as error:
    if error.response is not None and error.response.status_code == 401:
        st.session_state.pop("auth_token", None)
        st.session_state.pop("auth_user", None)
        st.rerun()
    st.error(f"Could not load Bundle Store: {extract_api_error(error)}")
    st.stop()
except requests.RequestException as error:
    st.error(f"API unavailable at {get_api_url()}: {error}")
    st.stop()

bundles = response.get("bundles", [])
st.caption(f"Showing {len(bundles)} bundle(s)")

if not bundles:
    st.info(
        "No bundles match your current filters. Try switching status to 'all' or "
        "visit Create Bundle to generate and save a new draft."
    )
    st.stop()

STATUS_BADGE = {
    "approved": ":green-badge[Approved]",
    "draft": ":orange-badge[Draft]",
    "archived": ":gray-badge[Archived]",
}

for start in range(0, len(bundles), 3):
    cols = st.columns(3)
    for col, bundle in zip(cols, bundles[start : start + 3]):
        with col:
            with st.container(border=True, height="stretch"):
                badge = STATUS_BADGE.get(bundle["status"], bundle["status"])
                st.markdown(f"**{bundle['name']}**  \n{badge}")
                st.caption(bundle["description"][:140])

                for code, pname in zip(bundle["product_codes"], bundle["product_names"]):
                    st.markdown(f"- `{code}` {pname}")

                ev = bundle.get("evidence") or {}
                conf_txt = f"{ev['confidence']:.0%}" if ev.get("confidence") is not None else "—"
                lift_txt = f"{ev['lift']:.2f}" if ev.get("lift") is not None else "—"
                score_txt = f"{ev['model_score']:.0%}" if ev.get("model_score") is not None else "—"

                st.markdown(
                    f"**Offer price:** ${bundle['discounted_price']:.2f} "
                    f"*(catalogue ${bundle['bundle_price']:.2f}, {bundle['discount_pct']:.0f}% off)*"
                )
                st.caption(f"Confidence: {conf_txt} · Lift: {lift_txt} · Score: {score_txt}")

                if st.button(
                    "View details & evidence",
                    key=f"store_view_{bundle['bundle_id']}",
                    icon=":material/visibility:",
                    width="stretch",
                ):
                    show_bundle_dialog(bundle["bundle_id"])
