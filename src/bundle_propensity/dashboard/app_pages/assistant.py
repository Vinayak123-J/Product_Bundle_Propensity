import uuid

import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import (
    extract_api_error,
    get_api_url,
    send_assistant_chat,
)

token = st.session_state.get("auth_token", "")

st.session_state.setdefault("assistant_session_id", uuid.uuid4().hex[:12])
st.session_state.setdefault("assistant_messages", [])
st.session_state.setdefault("assistant_pending_draft", None)

st.caption(
    "Ask about customer bundle recommendations, co-purchased products, approved bundles, "
    "or model performance. All answers come from real backend data and show their evidence."
)

SUGGESTIONS = {
    ":blue[:material/person_search:] Suggest a bundle for customer 17841": "Suggest a bundle for customer 17841",
    ":green[:material/storefront:] Show approved bundles": "Show approved bundles",
    ":orange[:material/shopping_basket:] Which products are bought together?": "Which products are bought together?",
    ":violet[:material/monitoring:] How good is the model?": "How good is the model?",
}


def _reset_chat() -> None:
    st.session_state["assistant_session_id"] = uuid.uuid4().hex[:12]
    st.session_state["assistant_messages"] = []
    st.session_state["assistant_pending_draft"] = None


with st.container(horizontal=True, horizontal_alignment="right"):
    st.button("New chat", icon=":material/refresh:", type="tertiary", on_click=_reset_chat)

for idx, msg in enumerate(st.session_state["assistant_messages"]):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("evidence_used"):
            with st.expander("Evidence used", icon=":material/fact_check:"):
                st.json(msg["evidence_used"])

pending_draft = st.session_state.get("assistant_pending_draft")
if pending_draft:
    with st.container(border=True):
        st.subheader("Confirm saving draft bundle")
        st.markdown(
            f"**{pending_draft['name']}** — ${pending_draft['bundle_price']:.2f} "
            f"({pending_draft['discount_pct']:.0f}% discount)"
        )
        for code, pname in zip(pending_draft["product_codes"], pending_draft["product_names"]):
            st.markdown(f"- `{code}` {pname}")
        st.caption(pending_draft.get("description", ""))

        with st.container(horizontal=True):
            if st.button(
                "Confirm & save draft",
                type="primary",
                icon=":material/save:",
                key="assistant_confirm_save_btn",
            ):
                try:
                    with st.spinner("Saving draft bundle..."):
                        res = send_assistant_chat(
                            token,
                            message=f"Confirm save draft '{pending_draft['name']}'",
                            session_id=st.session_state["assistant_session_id"],
                            confirm_draft=pending_draft,
                        )
                    st.session_state["assistant_pending_draft"] = None
                    st.session_state["assistant_messages"].append(
                        {"role": "user", "content": f"Confirm save draft '{pending_draft['name']}'"}
                    )
                    st.session_state["assistant_messages"].append(
                        {
                            "role": "assistant",
                            "content": res["reply"],
                            "evidence_used": res.get("evidence_used", []),
                        }
                    )
                    st.rerun()
                except requests.RequestException as error:
                    st.error(f"Could not save draft: {extract_api_error(error)}")

            if st.button("Cancel", icon=":material/cancel:", key="assistant_cancel_save_btn"):
                st.session_state["assistant_pending_draft"] = None
                st.session_state["assistant_messages"].append(
                    {
                        "role": "assistant",
                        "content": "Draft save canceled. Nothing was written to the store.",
                    }
                )
                st.rerun()

prompt = st.chat_input(
    "Ask about a customer, approved bundles, co-purchased products, or model metrics",
    key="assistant_chat_input",
)

if not st.session_state["assistant_messages"]:
    suggestions_slot = st.empty()
    picked = suggestions_slot.pills(
        "Try asking",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key=f"assistant_pills_{st.session_state['assistant_session_id']}",
    )
    if picked:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions_slot.empty()

if prompt:
    st.session_state["assistant_messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Checking models, rules, and Bundle Store..."):
                response = send_assistant_chat(
                    token,
                    message=prompt,
                    session_id=st.session_state["assistant_session_id"],
                )
            st.session_state["assistant_session_id"] = response["session_id"]
            st.session_state["assistant_pending_draft"] = response.get("pending_draft")
            reply_text = response["reply"]
            evidence = response.get("evidence_used", [])
            st.markdown(reply_text)
            if evidence:
                with st.expander("Evidence used", icon=":material/fact_check:"):
                    st.json(evidence)
            st.session_state["assistant_messages"].append(
                {
                    "role": "assistant",
                    "content": reply_text,
                    "evidence_used": evidence,
                }
            )
            if response.get("pending_draft"):
                st.rerun()
        except requests.RequestException as error:
            st.error(f"Assistant unavailable at {get_api_url()}: {extract_api_error(error)}")
