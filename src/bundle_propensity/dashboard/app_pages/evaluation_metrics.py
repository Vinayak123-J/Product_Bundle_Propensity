import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from bundle_propensity.dashboard.api_client import fetch_evaluation, get_api_url

try:
    data = fetch_evaluation()
except requests.RequestException as error:
    st.error(f"API unavailable at {get_api_url()}: {error}")
    st.stop()

metrics = data.get("metrics", {})
if not metrics:
    st.info("Run `python -m bundle_propensity.pipeline.run_all --steps train_propensity`.")
    st.stop()

st.subheader("Bundle propensity classifier")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}", border=True, height="stretch")
c2.metric("Precision", f"{metrics.get('precision', 0):.4f}", border=True, height="stretch")
c3.metric("Recall", f"{metrics.get('recall', 0):.4f}", border=True, height="stretch")
c4.metric("F1", f"{metrics.get('f1', 0):.4f}", border=True, height="stretch")
c5.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.4f}", border=True, height="stretch")

roc_rows = data.get("roc_curve", [])
if roc_rows:
    roc = pd.DataFrame(roc_rows)
    st.plotly_chart(
        px.line(
            roc,
            x="false_positive_rate",
            y="true_positive_rate",
            title="ROC curve",
            markers=True,
        ),
        width="stretch",
        alt="Best classifier true-positive rate versus false-positive rate",
    )

cm = data.get("confusion_matrix", {}).get("matrix")
if cm:
    st.plotly_chart(
        px.imshow(
            cm,
            text_auto=True,
            aspect="equal",
            labels={"x": "Predicted", "y": "Actual"},
            title="Confusion matrix",
        ),
        width="stretch",
        alt="Correct and incorrect positive and negative classification counts",
    )

st.caption(f"Temporal cutoff: {metrics.get('temporal_cutoff', 'Not recorded')}")

rec_metrics = data.get("recommender_metrics", {})
if rec_metrics:
    st.subheader("30-day product recommender (chronological holdout)")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Model", rec_metrics.get("model", "Unknown"), border=True, height="stretch")
    r2.metric(
        "Weighted ROC-AUC", f"{rec_metrics.get('roc_auc', 0):.4f}", border=True, height="stretch"
    )
    r3.metric(
        "Training samples",
        f"{rec_metrics.get('training_samples', 0):,}",
        border=True,
        height="stretch",
    )
    r4.metric(
        "Holdout samples",
        f"{rec_metrics.get('testing_samples', 0):,}",
        border=True,
        height="stretch",
    )
