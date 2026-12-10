"""Replay the held-out telemetry in CSV order, one observation at a time."""

import argparse
import csv
import math
import time
from collections import defaultdict, deque

import joblib
import pandas as pd

from scoring import score_readings
from incidents import IncidentTracker
from detect_anomalies import MODELS
from explore_data import CSV, METRICS
from feature_engineering import FEATURES, WINDOW, add_features


def replay(records, models):
    histories = {key: deque(seed, maxlen=WINDOW + 1)
                 for key, (_, _, seed) in models.items()}
    for record in records:
        key = (record["cloud_provider"], record["cluster_id"])
        model, cutoff, _ = models[key]
        timestamp = pd.Timestamp(record["timestamp"])
        if timestamp < cutoff:
            continue
        history = histories[key]
        if timestamp - history[-1]["timestamp"] != pd.Timedelta(minutes=5):
            raise ValueError(f"Expected the next five-minute reading for {key} at {timestamp}")
        values = {name: float(record[name]) for name in METRICS}
        if any(not math.isfinite(v) or v < 0 for v in values.values()) or values["cpu_percent"] > 100:
            raise ValueError(f"Invalid storage metric for {key} at {timestamp}")
        history.append({"timestamp": timestamp, **values})
        window = add_features(pd.DataFrame(history))
        current = window.tail(1)[FEATURES]
        score = None
        if current.notna().all(axis=None):
            score = score_readings(model, window, current.index).hybrid.iloc[0]
        yield timestamp, key, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=1, help="Seconds between readings (0 for full speed)")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error("--interval must be finite and non-negative")
    if not MODELS.exists():
        parser.exit(1, "Run python src/detect_anomalies.py first to train the replay models.\n")
    models = joblib.load(MODELS)
    trackers = defaultdict(IncidentTracker)
    count = alerts = 0
    with CSV.open(newline="") as stream:
        for timestamp, (provider, cluster), score in replay(csv.DictReader(stream), models):
            if count and args.interval:
                time.sleep(args.interval)
            count += 1
            status = "unscored"
            if score is not None:
                status = f"{'ALERT' if score > 0 else 'normal'}  score={score:+.6f}"
                alerts += int(score > 0)
            transition = trackers[provider, cluster].update(timestamp, score)
            if transition:
                status += f"  incident {transition}"
            print(f"{timestamp}  {provider}/{cluster}  {status}", flush=True)
    total = sum(len(tracker.incidents) for tracker in trackers.values())
    print(f"Replayed {count} readings, {alerts} alerts, {total} incidents.")


if __name__ == "__main__":
    main()
