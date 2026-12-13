import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import extract_api_error, get_api_url, login_user

st.caption(
    "Sign in to access the Bundle Store, create and manage bundle offers, "
    "run the Bundle Decision Engine, and explore model analytics."
)

with st.container(border=True):
    st.subheader("Account sign in")
    with st.form("login_form", border=False):
        username = st.text_input(
            "Username", placeholder="Enter your username", key="login_username"
        )
        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password",
            key="login_password",
        )
        submitted = st.form_submit_button(
            "Sign in",
            type="primary",
            icon=":material/login:",
        )

if submitted:
    if not username.strip() or not password:
        st.warning("Please enter both your username and password.")
    else:
        try:
            with st.spinner("Signing in..."):
                result = login_user(username.strip(), password)
            st.session_state["auth_token"] = result["access_token"]
            st.session_state["auth_user"] = result["user"]
            st.rerun()
        except requests.HTTPError as error:
            st.error(extract_api_error(error))
        except requests.RequestException as error:
            st.error(f"API unavailable at {get_api_url()}: {error}")

st.info(
    "Need an account? Ask an admin to create one or run "
    "`python scripts/create_user.py --username <name> --role admin`."
)
