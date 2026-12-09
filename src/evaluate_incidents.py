"""Evaluate the frozen reference model on eight newly generated weeks."""

import joblib
import pandas as pd

from detect_anomalies import MODELS
from explore_data import ROOT
from feature_engineering import FEATURES, WINDOW, add_features
from generate_data import generate_data
from incidents import IncidentTracker


def evaluate():
    model, _, _ = joblib.load(MODELS)["aws", "storage-01"]
    history = generate_data().tail(WINDOW)
    weeks, events = [], []
    for week in range(1, 9):
        seed = 42 + week
        data = generate_data(seed=seed)
        data["timestamp"] += pd.Timedelta(weeks=week)
        rows = add_features(pd.concat([history, data], ignore_index=True)).tail(len(data)).copy()
        history = data.tail(WINDOW)
        rows["score"] = -model.decision_function(rows[FEATURES])
        tracker = IncidentTracker()
        matched = set()
        for row in rows.itertuples():
            tracker.update(row.timestamp, row.score)
            if row.is_injected_anomaly and row.score > 0:
                matched.add(tracker.active.start)

        # Each injected interval has a contiguous run of one anomaly type.
        runs = rows.anomaly_type.ne(rows.anomaly_type.shift()).cumsum()
        delays = []
        injected = rows[rows.is_injected_anomaly]
        for _, event in injected.groupby(runs.loc[injected.index]):
            start = event.timestamp.iloc[0]
            hits = event[event.score > 0]
            delay = None
            if not hits.empty:
                delay = (hits.timestamp.iloc[0] - start).total_seconds() / 60
                delays.append(delay)
            events.append(dict(seed=seed, event=event.anomaly_type.iloc[0], start=start,
                               detected=delay is not None, delay_minutes=delay))
        false_incidents = len(tracker.incidents) - len(matched)
        weeks.append(dict(seed=seed, injected=injected.groupby(runs.loc[injected.index]).ngroups,
                          caught=len(delays), false_incidents=false_incidents,
                          false_incidents_per_day=false_incidents / 7))
    return pd.DataFrame(weeks), pd.DataFrame(events)


if __name__ == "__main__":
    weekly, events = evaluate()
    weekly.to_csv(ROOT / "reports/incident_weeks.csv", index=False)
    events.to_csv(ROOT / "reports/incident_events.csv", index=False)
    print(weekly.to_string(index=False))
    print(events.groupby("event").detected.agg(["sum", "count"]))
