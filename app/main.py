import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "src")]
import streamlit as st
from pymongo.errors import PyMongoError

from src.utils.ui import database

st.set_page_config(layout="wide")
st.sidebar.title("Basket lab")
st.sidebar.caption("ONLINE RETAIL II  /  CAMPAIGNS")
pages = [
    ("overview", "Overview", "space_dashboard"),
    ("insights", "Data Insights", "monitoring"),
    ("explore", "Bundle Explorer", "inventory_2"),
    ("customers", "Customer Propensity", "group"),
    ("score", "New Data Upload and Scoring", "upload_file"),
    ("performance", "Model Performance", "query_stats"),
    ("assistant", "AI Assistant", "forum"),
]
page = st.navigation(
    [
        st.Page(f"pages/{slug}.py", title=name, icon=f":material/{icon}:", url_path=slug)
        for slug, name, icon in pages
    ]
)
try:
    db = database()
    db.command("ping")
    if db.runs.find_one({"_id": "retail"}) is None:
        st.warning("No completed run. Run python scripts/load_to_mongo.py first.")
        st.stop()
    with st.spinner("Loading campaign data…"):
        page.run()
except PyMongoError:
    st.error(
        "MongoDB unavailable. Start the MongoDB service, check MONGO_URI and MONGO_DB in .env, then refresh."
    )
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
