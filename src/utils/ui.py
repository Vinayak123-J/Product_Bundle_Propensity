import pandas as pd
import streamlit as st
from pymongo.database import Database

from src.db.store import connect


@st.cache_resource
def database() -> Database:
    """Reuse the MongoClient pool across Streamlit reruns."""
    return connect()


@st.cache_data(ttl=60)
def report() -> dict:
    """Return a short-lived copy of the published report."""
    return database().runs.find_one({"_id": "retail"})


@st.cache_data(ttl=60)
def catalogue() -> list[dict]:
    """Read the current mined pairs in support order."""
    return list(database().bundles.find({"source": "retail"}, {"_id": 0}).sort("support", -1))


def choose():
    by_id = {p["bundle"]: p for p in catalogue()}
    return by_id[
        st.selectbox(
            "Product pair",
            list(by_id),
            format_func=lambda k: by_id[k]["name"],
            key="pair",
        )
    ]


def cards(values):
    for col, (label, value) in zip(st.columns(len(values)), values.items()):
        col.metric(label, value, border=True)


def sales(r):
    df = pd.DataFrame(r["sales"])
    st.subheader("Monthly sales · GBP")
    st.echarts_chart(
        {
            "dataset": {"source": df},
            "tooltip": {"trigger": "axis"},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value"},
            "grid": {"left": 80, "right": 20, "bottom": 40, "top": 15},
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": "InvoiceDate", "y": "Revenue"},
                    "itemStyle": {"color": "#08796F", "borderRadius": [4, 4, 0, 0]},
                }
            ],
        },
        height=290,
        alt="Gross merchandise sales by month. December 2011 ends on the ninth.",
    )
    st.caption("Positive sales only. December 2011 covers nine days.")
