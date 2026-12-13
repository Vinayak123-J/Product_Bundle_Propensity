import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from src.features.snapshot import FEATURES


def compare(train, test):
    y = test.target
    results = {}

    def evaluate(name, scores):
        rank = np.argsort(-np.asarray(scores), kind="stable")[:500]
        precision = y.iloc[rank].mean()
        results[name] = dict(
            roc_auc=roc_auc_score(y, scores),
            average_precision=average_precision_score(y, scores),
            precision_500=precision,
            lift_500=precision / y.mean(),
        )

    evaluate("Popularity", test.bundle.map(train.groupby("bundle").target.mean()))
    models = {
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "Boosted": HistGradientBoostingClassifier(
            max_iter=70,
            max_leaf_nodes=8,
            min_samples_leaf=150,
            learning_rate=0.06,
            l2_regularization=5,
            early_stopping=False,
            random_state=42,
        ),
    }
    for name, model in models.items():
        model.fit(train[FEATURES], train.target)
        evaluate(name, model.predict_proba(test[FEATURES])[:, 1])
    return models["Boosted"], results
