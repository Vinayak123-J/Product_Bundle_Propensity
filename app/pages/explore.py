from datetime import datetime, timezone

from src.utils.ui import cards, choose, database, pd, st

st.title("Bundle explorer")
p = choose()
cards(
    {
        "Support": f"{p['support']:.2%}",
        "Confidence": f"{p['confidence']:.2%}",
        "Association lift": f"{p['lift']:.2f}×",
    }
)
st.write(
    f"Among invoices with {p['a']}, {p['confidence']:.1%} also contained {p['b']}. That is {p['lift']:.1f} times its usual rate before October 2010."
)
db = database()
st.subheader("Campaign simulator")
a, b, c = st.columns(3)
n = a.slider("Highest ranked customers", 10, 1000, 100, 10)
discount = b.slider("Discount (%)", 0, 50, 10)
uplift = c.slider("Assumed relative response change (%)", -50, 100, 0)
df = pd.DataFrame(
    db.predictions.find(
        {"bundle": p["bundle"]},
        {
            "_id": 0,
            "CustomerID": 1,
            "probability": 1,
            "count_a": 1,
            "count_b": 1,
            "together": 1,
        },
    )
    .sort("probability", -1)
    .limit(n)
)
orders = (df.probability * (1 + uplift / 100)).clip(upper=1).sum()
price = p["price"] * (1 - discount / 100)
cards(
    {
        "Estimated orders": f"{orders:.1f}",
        "Estimated pair price": f"£{price:.2f}",
        "Estimated gross revenue": f"£{price * orders:,.2f}",
    }
)
st.caption(
    "Estimate assumes one pair per buyer at median unit prices. Discount changes price only. Response change is your assumption. No measured causal effect, costs or returns."
)
st.download_button(
    "Download targets",
    df.to_csv(index=False),
    p["bundle"] + ".csv",
    "text/csv",
    type="primary",
)
with st.container(horizontal=True):
    for action in ["Accept", "Reject"]:
        if st.button(action, key=action):
            db.feedback.insert_one(
                dict(
                    bundle=p["bundle"],
                    decision=action,
                    created=datetime.now(timezone.utc),
                    discount=discount,
                    audience=n,
                    uplift=uplift,
                )
            )
            st.success("Decision saved")
st.dataframe(
    df,
    hide_index=True,
    alt="Ranked customers and past invoice counts for each item and both together",
)
