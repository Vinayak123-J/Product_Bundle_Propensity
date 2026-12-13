from src.utils.ui import cards, pd, report, st

r = report()
st.title("Model performance")
st.write("Holdout · 10 October through 8 December 2011 · both products on one invoice")
cards(
    {
        "Customer–pair rows": f"{r['test_rows']:,}",
        "Purchases": r["events"],
        "Positive rate": f"{r['events'] / r['test_rows']:.2%}",
    }
)
df = pd.DataFrame(r["metrics"]).T
df.columns = ["ROC AUC", "PR AUC (AP)", "Precision @500", "Lift @500"]
st.dataframe(
    df.round(5),
    alt="Model comparison on a fixed global audience of 500 customer and pair combinations",
)
st.write(
    "Boosted trees rank highest by average precision. Logistic regression wins by one purchase at 500. One customer can appear in several campaigns."
)
st.caption(
    "Popularity uses historical conversion per pair. Test ties use a fixed shuffle. Lift divides precision by the overall holdout purchase rate."
)
