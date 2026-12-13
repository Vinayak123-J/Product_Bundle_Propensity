from src.utils.ui import st, database
from src.assistant.answers import answer

st.title("AI assistant")
st.caption("Local question matching · MongoDB results · no API key")
st.write(
    "Ask about peak sales, most frequent bundle, highest lift, model precision, feedback or a customer ID."
)
if "history" not in st.session_state:
    st.session_state.history = []
if q := st.chat_input(
    "Ask about a campaign or customer", max_chars=300, key="question"
):
    st.session_state.history.append((q, answer(q, database())))
for prompt, response in st.session_state.history[-8:]:
    st.chat_message("user").text(prompt)
    st.chat_message("assistant").write(response)
