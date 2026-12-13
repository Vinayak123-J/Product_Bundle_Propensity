import pandas as pd
from mlxtend.frequent_patterns import fpgrowth
from mlxtend.preprocessing import TransactionEncoder


def mine(history: pd.DataFrame) -> pd.DataFrame:
    """Mine positive-lift pairs using discovery invoices only."""
    baskets = history.groupby("InvoiceNo").StockCode.unique().tolist()
    encoder = TransactionEncoder().fit(baskets)
    matrix = pd.DataFrame.sparse.from_spmatrix(
        encoder.transform(baskets, sparse=True), columns=encoder.columns_
    )
    sets = fpgrowth(matrix, min_support=0.004, use_colnames=True, max_len=2)
    rates = dict(zip(sets.itemsets, sets.support))
    rows = []
    for pair, s in rates.items():
        if len(pair) != 2:
            continue
        a, b = sorted(pair)
        x, y = rates[frozenset([a])], rates[frozenset([b])]
        if s > x * y:
            rows.append(
                dict(
                    bundle=a + "-" + b,
                    a=a,
                    b=b,
                    support=s,
                    confidence=s / x,
                    lift=s / (x * y),
                )
            )
    if not rows:
        raise ValueError("No positive-lift pairs meet the discovery threshold.")
    return pd.DataFrame(rows).sort_values(["support", "bundle"], ascending=[False, True]).head(20)
