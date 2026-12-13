from src.utils.ui import database, st, pd

st.title("Customer propensity")
db = database()
ids = sorted(db.customers.distinct("CustomerID", {"_id": {"$regex": "^retail:"}}))
customer = st.selectbox("Customer ID", ids)
for i, p in enumerate(
    db.predictions.find({"CustomerID": customer}).sort("probability", -1)
):
    item = db.bundles.find_one({"_id": "retail:" + p["bundle"]})
    with st.container(border=True):
        st.caption(f"RANK {i + 1:02}   /   {p['bundle']}")
        st.subheader(item["name"].title())
        st.write(
            f"**{p['probability']:.2%}** estimated chance over 60 days. Last purchase {p['days']} days ago across a history of {p['orders']} orders."
        )
        st.write(
            f"Past invoices with the first item · {p['count_a']}   /   second · {p['count_b']}   /   both · {p['together']}. The items co-occurred {p['lift']:.1f}× as often as independence predicts."
        )
st.caption("These are historical signals used for ranking, not causal explanations.")
