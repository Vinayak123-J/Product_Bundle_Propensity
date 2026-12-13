import joblib
from src.utils.ui import st, pd, catalogue
from src.features.snapshot import snapshot, score
from src.data.retail import clean

st.title("New data upload and scoring")
st.write(
    "Upload complete customer histories as a CSV. Scores use the day after the last sale as the forecast date. Files stay in this session."
)
st.code("Invoice,StockCode,Quantity,InvoiceDate,Price,Customer ID")
file = st.file_uploader(
    "Transaction history · up to 20 MB", type="csv", max_upload_size=20
)
if file:
    try:
        d = clean(pd.read_csv(file))
        at = d.InvoiceDate.max().normalize() + pd.Timedelta(days=1)
        if d.CustomerID.nunique() > 10000:
            raise ValueError("Limit uploads to 10,000 identified customers.")
        pairs = pd.DataFrame(catalogue())
        result = score(joblib.load("models/pairs.joblib"), snapshot(d, pairs, at))
        st.caption(
            f"Forecast from {at.date()} · {len(d):,} valid lines · {d.CustomerID.nunique()} customers. Anonymous rows excluded from scoring."
        )
        st.dataframe(
            result.head(100),
            hide_index=True,
            alt="Top 100 customer and pair probabilities",
        )
        st.download_button(
            "Download all predictions",
            result.to_csv(index=False),
            "scores.csv",
            "text/csv",
        )
    except (ValueError, OverflowError, TypeError) as error:
        st.error(f"Check CSV columns, dates and values. {error}")
