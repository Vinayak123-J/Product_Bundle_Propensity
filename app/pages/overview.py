from src.utils.ui import st, report, cards, catalogue, database, sales

r = report()
st.caption("CAMPAIGN PLANNING  /  " + r["as_of"])
st.title("Which products belong together?")
st.write("Explore purchase patterns and rank returning customers for the next 60 days.")
cards(
    {
        "Invoices": f"{r['invoices']:,}",
        "Known customers": f"{database().customers.count_documents({'_id': {'$regex': '^retail:'}}):,}",
        "Candidate pairs": len(catalogue()),
        "Test hits per 500": round(500 * r["metrics"]["Boosted"]["precision_500"]),
    }
)
left, right = st.columns([2, 1])
with left:
    sales(r)
with right.container(border=True):
    p = catalogue()[0]
    st.badge("Most frequent discovery pair")
    st.subheader(p["name"].title())
    st.write(
        f"Found together on {p['support']:.2%} of discovery invoices, {p['lift']:.1f} times the independent rate."
    )
    st.page_link(
        "pages/explore.py", label="Explore audience", icon=":material/arrow_forward:"
    )
