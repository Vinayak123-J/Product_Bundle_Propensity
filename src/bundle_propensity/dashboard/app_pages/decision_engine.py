import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import (
    extract_api_error,
    fetch_customer_ids,
    fetch_decision_backtest,
    fetch_decision_for_customer,
    get_api_url,
    simulate_decision_profit,
)

token = st.session_state.get("auth_token", "")

st.caption(
    "Decide whether to offer a bundle or hold back ('No offer'), inspect real model and rule "
    "evidence, verify leakage-free backtest proof, and simulate profit under your own assumptions."
)

decide_tab, prove_tab, simulate_tab = st.tabs(
    ["1. Decide & Explain", "2. Prove (Backtest)", "3. Simulate Profit"],
    on_change="rerun",
)

if decide_tab.open:
    with decide_tab:
        c_search, c_select = st.columns([1, 2])
        with c_search:
            cust_query = st.text_input(
                "Filter Customer ID",
                placeholder="e.g. 17841",
                key="de_customer_search",
            )
        try:
            cust_ids = fetch_customer_ids(cust_query, limit=300)["customer_ids"]
        except requests.RequestException as error:
            st.error(f"Could not load customers from {get_api_url()}: {error}")
            st.stop()

        if not cust_ids:
            st.warning("No matching Customer ID found.")
        else:
            with c_select:
                selected_cid = st.selectbox(
                    "Select customer",
                    cust_ids,
                    format_func=lambda v: f"Customer {v}",
                    key="de_customer_select",
                )
            try:
                with st.spinner("Evaluating propensity, recommender, and association rules..."):
                    decision = fetch_decision_for_customer(token, int(selected_cid))
            except requests.RequestException as error:
                st.error(f"Decision Engine error: {extract_api_error(error)}")
                st.stop()

            if decision["decision"] == "Offer bundle" and decision.get("bundle"):
                bundle = decision["bundle"]
                st.success(
                    f"Decision: Offer bundle (${bundle['bundle_price']:.2f}) — {decision['decision_reason']}",
                    icon=":material/check_circle:",
                )
                items_df = pd.DataFrame(bundle["items"])
                st.dataframe(
                    items_df,
                    width="stretch",
                    hide_index=True,
                    alt="Recommended bundle items with real prices and recommender probabilities",
                    column_config={
                        "stock_code": st.column_config.TextColumn("StockCode"),
                        "description": st.column_config.TextColumn("Product"),
                        "unit_price": st.column_config.NumberColumn("Unit price", format="$%.2f"),
                        "recommender_probability": st.column_config.NumberColumn(
                            "30-day probability", format="%.3f"
                        ),
                        "purchased_before": st.column_config.CheckboxColumn("Bought before"),
                    },
                )
                st.session_state["de_last_bundle_price"] = float(bundle["bundle_price"])
            else:
                st.warning(
                    f"Decision: No offer — {decision['decision_reason']}",
                    icon=":material/warning:",
                )

            ev = decision["evidence"]
            hist = ev["customer_history"]
            scores = ev["model_scores"]
            rule = ev.get("association_rule")

            st.subheader("Evidence card")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Past orders", f"{hist['total_orders']:,}", border=True, height="stretch")
            m2.metric(
                "Total spending", f"${hist['total_spending']:,.2f}", border=True, height="stretch"
            )
            m3.metric(
                "Propensity score",
                f"{scores['propensity_score']:.1%} ({scores['propensity_tier']})",
                border=True,
                height="stretch",
            )
            m4.metric(
                "Days since last order",
                f"{hist['days_since_last_order']:,}",
                border=True,
                height="stretch",
            )

            for warn in ev.get("warnings", []):
                st.warning(warn, icon=":material/warning:")

            left_col, right_col = st.columns(2)
            with left_col:
                with st.container(border=True):
                    st.markdown("**Customer's top past purchases**")
                    past_df = pd.DataFrame(hist["top_past_purchases"])
                    if past_df.empty:
                        st.info("No past purchases found.")
                    else:
                        st.dataframe(
                            past_df,
                            width="stretch",
                            hide_index=True,
                            alt="Customer's top historical products by invoice frequency and quantity",
                        )
            with right_col:
                with st.container(border=True):
                    st.markdown("**Association rule evidence**")
                    if rule:
                        r1, r2, r3 = st.columns(3)
                        r1.metric(
                            "Support", f"{rule['support']:.2%}", border=True, height="stretch"
                        )
                        r2.metric(
                            "Confidence", f"{rule['confidence']:.1%}", border=True, height="stretch"
                        )
                        r3.metric("Lift", f"{rule['lift']:.2f}", border=True, height="stretch")
                        st.caption(
                            f"If bought: {', '.join(rule['antecedent_names'])} → "
                            f"Pairs with: {', '.join(rule['consequent_names'])}"
                        )
                    else:
                        st.info("No matching association rule met the confidence/lift threshold.")

                    st.markdown("**Top 30-day recommender items**")
                    top_rec_df = pd.DataFrame(scores.get("top_recommender_items", []))
                    if not top_rec_df.empty:
                        st.dataframe(
                            top_rec_df,
                            width="stretch",
                            hide_index=True,
                            alt="Highest-scoring products from the 30-day recommender model",
                        )

if prove_tab.open:
    with prove_tab:
        try:
            with st.spinner("Loading backtest report..."):
                bt = fetch_decision_backtest(token)
        except requests.RequestException as error:
            st.error(f"Could not load backtest report: {extract_api_error(error)}")
            bt = None

        if bt:
            win = bt["backtest_window"]
            st.info(bt["leakage_guarantee"], icon=":material/info:")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Holdout window",
                f"{win['backtest_start']} → {win['backtest_end']}",
                border=True,
                height="stretch",
            )
            c2.metric(
                "Active customers tested",
                f"{win['evaluated_active_customers']:,}",
                border=True,
                height="stretch",
            )
            c3.metric(
                "Customers buying in holdout",
                f"{win['customers_with_future_purchase']:,}",
                border=True,
                height="stretch",
            )
            c4.metric(
                "Pre-cutoff rules mined",
                f"{win['pre_cutoff_rules_count']:,}",
                border=True,
                height="stretch",
            )

            strat_df = pd.DataFrame(bt["strategies"])
            st.dataframe(
                strat_df,
                width="stretch",
                hide_index=True,
                alt="Backtest comparison across Decision Engine, Best-sellers only, and Association rules only",
            )

            melted = strat_df.melt(
                id_vars=["strategy"],
                value_vars=["coverage", "hit_rate", "precision", "multi_item_precision"],
                var_name="Metric",
                value_name="Rate",
            )
            fig = px.bar(
                melted,
                x="Metric",
                y="Rate",
                color="strategy",
                barmode="group",
                title="Unseen holdout comparison (coverage, hit rate, precision)",
            )
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Comparison of Decision Engine versus Best-sellers and Association rules on unseen holdout",
            )

if simulate_tab.open:
    with simulate_tab:
        st.info(
            "User-Assumed Simulation Only — NOT a model prediction. "
            "The Online Retail II dataset contains no product cost or discount-response data.",
            icon=":material/info:",
        )
        default_price = float(st.session_state.get("de_last_bundle_price", 10.0))
        with st.form("de_simulate_form", border=True):
            s1, s2, s3 = st.columns(3)
            with s1:
                bundle_price = st.number_input(
                    "Bundle price ($)",
                    min_value=0.01,
                    max_value=100_000.0,
                    value=default_price,
                    step=0.5,
                )
                discount_pct = st.number_input(
                    "Discount (%)", min_value=0.0, max_value=100.0, value=10.0, step=1.0
                )
            with s2:
                gross_margin_pct = st.number_input(
                    "Assumed gross margin (%)", min_value=0.0, max_value=100.0, value=40.0, step=1.0
                )
                expected_uptake_pct = st.number_input(
                    "Assumed expected uptake (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=15.0,
                    step=1.0,
                )
            with s3:
                target_customers = st.number_input(
                    "Target customers", min_value=1, max_value=1_000_000, value=100, step=10
                )
            sim_submit = st.form_submit_button(
                "Run assumption simulation",
                type="primary",
                icon=":material/calculate:",
            )

        if sim_submit:
            try:
                sim = simulate_decision_profit(
                    token,
                    {
                        "bundle_price": float(bundle_price),
                        "discount_pct": float(discount_pct),
                        "gross_margin_pct": float(gross_margin_pct),
                        "expected_uptake_pct": float(expected_uptake_pct),
                        "target_customers": int(target_customers),
                    },
                )
                res = sim["results"]
                st.caption(sim["disclaimer"])
                r1, r2, r3, r4 = st.columns(4)
                r1.metric(
                    "Discounted price",
                    f"${res['discounted_bundle_price']:,.2f}",
                    border=True,
                    height="stretch",
                )
                r2.metric(
                    "Profit / accepted bundle",
                    f"${res['profit_per_accepted_bundle']:,.2f}",
                    border=True,
                    height="stretch",
                )
                r3.metric(
                    "Expected revenue",
                    f"${res['expected_revenue']:,.2f}",
                    border=True,
                    height="stretch",
                )
                r4.metric(
                    "Expected profit",
                    f"${res['expected_profit']:,.2f}",
                    border=True,
                    height="stretch",
                )
                if not res["margin_positive"]:
                    st.warning(
                        "At this discount and assumed margin, unit profit is zero or negative."
                    )
            except requests.RequestException as error:
                st.error(f"Simulation failed: {extract_api_error(error)}")
