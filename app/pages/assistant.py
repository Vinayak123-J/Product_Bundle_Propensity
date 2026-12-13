"""Campaign chat, scoped to one browser session."""

import streamlit as st

from src.assistant.answers import QUESTIONS, ask
from src.utils.ui import catalogue, database

st.caption("BASKET LAB  /  DECISION SUPPORT")
title, clear = st.columns([4, 1], vertical_alignment="bottom")
title.title("AI Assistant")
if clear.button("Clear chat", icon=":material/delete_sweep:", width="stretch"):
    st.session_state.campaign_chat = []
history = st.session_state.setdefault("campaign_chat", [])
st.caption("Answers include their source. Customer rankings always stay local.")
with st.container(border=True):
    pairs = catalogue()
    if not pairs:
        st.warning("Load mined bundles before asking about products.")
    names = {p["bundle"]: p["name"] for p in pairs}
    products = sorted({p[k] for p in pairs for k in ("a", "b")})
    left, right = st.columns([1, 3])
    product = left.selectbox("Product code", products, key="chat_product")
    bundle = right.selectbox(
        "Campaign bundle",
        list(names),
        format_func=lambda k: f"{k}  ·  {names[k]}",
        key="chat_bundle",
    )
    st.caption(
        "Use these selections for “this product” and “this bundle”, or include stock codes in your question."
    )
st.subheader("Suggested questions")
prompt = None
with st.container(horizontal=True):
    for i, question in enumerate(QUESTIONS):
        if st.button(question, key=f"suggest_{i}"):
            prompt = question
typed = st.chat_input("Ask about a campaign or customer", max_chars=300, key="question")
if prompt or typed:
    with st.spinner("Checking the campaign records…"):
        reply = ask(prompt or typed, database(), product=product, bundle=bundle)
    history.append((prompt or typed, reply))
    del history[:-20]
for i, (question, reply) in enumerate(reversed(history)):
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        st.text(reply.text)
        st.caption(f"{reply.mode}  /  {reply.source}")
        if reply.rows:
            with st.expander("Source data", expanded=i == 0):
                st.dataframe(
                    reply.rows, hide_index=True, alt="Retrieved evidence supporting this answer"
                )
