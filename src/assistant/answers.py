import re


def answer(question, db):
    q = question.lower()
    r = db.runs.find_one({"_id": "retail"})
    customer = re.search(r"customer\s+#?(\d{1,9})\b", q)
    if customer:
        row = db.predictions.find_one(
            {"CustomerID": int(customer[1])}, sort=[("probability", -1)]
        )
        if not row:
            return "No scored customer with that ID."
        return f"Top pair {row['bundle']} has probability {row['probability']:.2%} over 60 days. Prior shared orders · {row['together']}."
    if any(w in q for w in ("model", "auc", "precision", "performance")):
        return " · ".join(
            f"{name} average precision {m['average_precision']:.4f}"
            for name, m in r["metrics"].items()
        )
    if any(w in q for w in ("sales", "revenue", "month")):
        best = max(r["sales"], key=lambda x: x["Revenue"])
        return (
            f"Peak gross sales were £{best['Revenue']:,.2f} in {best['InvoiceDate']}."
        )
    if "feedback" in q:
        return " · ".join(
            f"{k} {db.feedback.count_documents({'decision': k})}"
            for k in ["Accept", "Reject"]
        )
    if any(w in q for w in ("pair", "lift", "bundle", "support")):
        key = "lift" if "lift" in q else "support"
        p = db.bundles.find_one({"source": "retail"}, sort=[(key, -1)])
        return f"Highest {key} among candidates · {p['name']} with {p['support']:.2%} support and {p['lift']:.2f}× lift."
    return "Try peak sales, highest lift, model precision, feedback, or customer followed by an ID."
