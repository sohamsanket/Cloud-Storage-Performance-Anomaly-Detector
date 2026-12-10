"""Compare three frozen detectors on fresh weeks of varied synthetic traffic."""

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from detect_anomalies import detect
from explore_data import ROOT
from feature_engineering import WINDOW, add_features
from generate_data import generate_data
from incidents import IncidentTracker
from scoring import score_readings


def benchmark():
    models = {}
    reference = generate_data()
    detect(reference, models)
    model, _, _ = models["aws", "storage-01"]
    history = reference.tail(WINDOW)
    results, events = [], []
    for week, seed in enumerate(range(101, 113), start=1):
        data = generate_data(seed=seed, varied=True)
        data["timestamp"] += pd.Timedelta(weeks=week)
        rows = add_features(pd.concat([history, data], ignore_index=True))
        history = data.tail(WINDOW)
        trial = rows.iloc[WINDOW:]
        scores = score_readings(model, rows, trial.index)
        truth = trial.is_injected_anomaly
        runs = trial.anomaly_type.ne(trial.anomaly_type.shift()).cumsum()
        for name, score in scores.items():
            tracker = IncidentTracker()
            matched = set()
            for timestamp, value, injected in zip(trial.timestamp, score, truth):
                tracker.update(timestamp, value)
                if injected and value > 0:
                    matched.add(tracker.active.start)
            for _, event in trial[truth].groupby(runs[truth]):
                hits = event[score.loc[event.index] > 0]
                delay = (hits.timestamp.min() - event.timestamp.min()).total_seconds() / 60
                events.append(dict(model=name, seed=seed, event=event.anomaly_type.iloc[0],
                                   start=event.timestamp.min(), readings=len(event),
                                   detected=bool(len(hits)), delay_minutes=delay))
            results.append(dict(model=name, truth=truth, alerts=score > 0,
                                false_incidents=len(tracker.incidents) - len(matched)))

    events = pd.DataFrame(events)
    summaries = []
    for name, group in events.groupby("model"):
        trials = [result for result in results if result["model"] == name]
        truth = pd.concat([trial["truth"] for trial in trials])
        alerts = pd.concat([trial["alerts"] for trial in trials])
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, alerts, average="binary", zero_division=0)
        summaries.append(dict(model=name, precision=precision, recall=recall, f1=f1,
                              caught=group.detected.sum(), injected=len(group),
                              median_delay_minutes=group.delay_minutes.median(),
                              false_incidents_per_day=sum(t["false_incidents"] for t in trials) / (7 * len(trials))))
    return pd.DataFrame(summaries), events


if __name__ == "__main__":
    summary, events = benchmark()
    summary.to_csv(ROOT / "reports/benchmark.csv", index=False)
    events.to_csv(ROOT / "reports/benchmark_events.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(events.groupby(["event", "model"]).detected.sum().unstack())
