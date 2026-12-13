from src.utils.ui import st, report, cards, sales, database, pd

r = report()
st.title("Data insights")
cards(
    {
        "Raw lines": f"{r['raw']:,}",
        "Removed": f"{r['raw'] - r['clean']:,}",
        "Anonymous sales lines": f"{r['clean'] - r['identified']:,}",
    }
)
sales(r)
st.subheader("Returning customer profiles")
df = pd.DataFrame(
    database().customers.find(
        {"_id": {"$regex": "^retail:"}}, {"_id": 0, "CustomerID": 0}
    )
)
st.dataframe(
    df.describe().round(2),
    alt="Distribution of days since purchase, lifetime invoices and spend in GBP",
)
st.caption("Anonymous lines contribute to sales and basket discovery only.")
