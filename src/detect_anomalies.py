"""Fit a model per cluster and evaluate later observations."""

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from explore_data import CSV, METRICS, ROOT, load_metrics
from feature_engineering import FEATURES, WINDOW, add_features

RESULT = ROOT / "data/processed/storage_predictions.csv"
EVALUATION = ROOT / "reports/evaluation.csv"


MODELS = ROOT / "data/processed/replay_models.joblib"


def detect(rows, replay_models=None):
    rows = add_features(rows)
    cutoff = rows["timestamp"].min() + pd.Timedelta(days=3)
    rows["split"] = "test"
    rows.loc[rows["timestamp"] < cutoff, "split"] = "train"
    complete = rows[FEATURES].notna().all(axis=1)
    train = complete & rows["split"].eq("train")
    test = complete & rows["split"].eq("test")
    if not train.any() or not test.any():
        raise ValueError("Each cluster needs complete features before and after day three.")

    evaluations = []
    for name, columns in [("raw", list(METRICS)), ("engineered", FEATURES)]:
        model = IsolationForest(n_estimators=150, contamination=0.02, random_state=42)
        model.fit(rows.loc[train, columns])
        scores = -model.decision_function(rows.loc[test, columns])
        alerts = scores > 0
        truth = rows.loc[test, "is_injected_anomaly"]
        tn, fp, fn, tp = confusion_matrix(truth, alerts, labels=[False, True]).ravel()
        evaluations.append({
            "cloud_provider": rows["cloud_provider"].iloc[0], "cluster_id": rows["cluster_id"].iloc[0],
            "model": name, "true_negative": tn, "false_positive": fp, "false_negative": fn,
            "true_positive": tp, "precision": precision_score(truth, alerts, zero_division=0),
            "recall": recall_score(truth, alerts, zero_division=0),
        })
        if name == "engineered":
            if replay_models is not None:
                history = rows.loc[rows["split"].eq("train"), ["timestamp", *METRICS]].tail(WINDOW)
                key = (rows["cloud_provider"].iloc[0], rows["cluster_id"].iloc[0])
                replay_models[key] = (model, cutoff, history.to_dict("records"))
            rows.loc[test, "anomaly_score"] = scores
            rows["predicted_anomaly"] = pd.Series(pd.NA, index=rows.index, dtype="boolean")
            rows.loc[test, "predicted_anomaly"] = alerts
    return rows, evaluations


def main():
    replay_models = {}
    predictions = []
    evaluations = []
    for _, cluster in load_metrics(CSV).groupby(["cloud_provider", "cluster_id"]):
        rows, metrics = detect(cluster, replay_models)
        predictions.append(rows)
        evaluations.extend(metrics)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions).to_csv(RESULT, index=False)
    report = pd.DataFrame(evaluations)
    report.to_csv(EVALUATION, index=False)
    joblib.dump(replay_models, MODELS)
    print(report.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
