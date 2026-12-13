"""Market basket association rules via Apriori and FP-Growth."""

from __future__ import annotations

import logging

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from bundle_propensity.config import get_settings
from bundle_propensity.pipeline.data.loader import load_cleaned_transactions


def run_association_rules(min_support: float = 0.02, top_n_products: int = 300) -> pd.DataFrame:
    """Compute association rules on cleansed transactions and write CSV report."""
    settings = get_settings()
    df = load_cleaned_transactions()

    top_codes = df["StockCode"].value_counts().head(top_n_products).index
    basket = (
        df[df["StockCode"].isin(top_codes)]
        .groupby(["InvoiceNo", "StockCode"])["Quantity"]
        .sum()
        .unstack(fill_value=0)
        .gt(0)
    )

    apriori_items = apriori(basket, min_support=min_support, use_colnames=True)
    fp_items = fpgrowth(basket, min_support=min_support, use_colnames=True)
    logging.getLogger(__name__).info("%s %s", "Apriori frequent itemsets:", len(apriori_items))
    logging.getLogger(__name__).info("%s %s", "FP-Growth frequent itemsets:", len(fp_items))

    rules = association_rules(fp_items, metric="lift", min_threshold=1.0).sort_values(
        ["lift", "confidence", "support"], ascending=False
    )
    rules["antecedents"] = rules["antecedents"].apply(
        lambda values: ", ".join(sorted(map(str, values)))
    )
    rules["consequents"] = rules["consequents"].apply(
        lambda values: ", ".join(sorted(map(str, values)))
    )

    settings.association_rules_path.parent.mkdir(parents=True, exist_ok=True)
    rules.to_csv(settings.association_rules_path, index=False)
    logging.getLogger(__name__).info(
        f"Saved {len(rules):,} association rules: {settings.association_rules_path}"
    )
    return rules


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_association_rules()
