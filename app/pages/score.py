import joblib

from bundle_propensity.config import PAIR_MODEL
from src.data.retail import clean
from src.features.snapshot import score, snapshot
from src.utils.ui import catalogue, pd, st


@st.cache_resource(max_entries=1)
def load_model(modified: int):
    """Cache the trusted local estimator until the artifact changes."""
    return joblib.load(PAIR_MODEL)


st.title("New data upload and scoring")
st.write(
    "Upload complete customer histories as a CSV. Scores use the day after the last sale as the forecast date. Files stay in this session."
)
st.code("Invoice,StockCode,Quantity,InvoiceDate,Price,Customer ID")
file = st.file_uploader("Transaction history · up to 20 MB", type="csv", max_upload_size=20)
if file:
    try:
        d = clean(pd.read_csv(file))
        at = d.InvoiceDate.max().normalize() + pd.Timedelta(days=1)
        if d.CustomerID.nunique() > 10000:
            raise ValueError("Limit uploads to 10,000 identified customers.")
        pairs = pd.DataFrame(catalogue())
        result = score(load_model(PAIR_MODEL.stat().st_mtime_ns), snapshot(d, pairs, at))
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
