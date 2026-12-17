"""Continuously score the reference cluster and commit each observation."""

import argparse
import hashlib
import math
import time
from functools import lru_cache

import joblib
import pandas as pd
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert

from detect_anomalies import MODELS
from explore_data import CSV, METRICS, load_metrics
from feature_engineering import FEATURES, WINDOW, add_features
from generate_data import SAMPLES_PER_DAY, generate_data
from incidents import Incident, IncidentTracker
from scoring import explain_alerts, score_readings
from storage import database, incidents, predictions, readings, runs, schema, streams

CLUSTER = ("aws", "storage-01")


@lru_cache(maxsize=1)
def synthetic_week(week):
    return generate_data(seed=1000 + week, varied=True)


class Monitor:
    def __init__(self, engine):
        self.engine = engine
        self.model, self.cutoff, self.seed = joblib.load(MODELS)[CLUSTER]
        data = load_metrics(CSV)
        cluster = data[(data.cloud_provider == CLUSTER[0]) & (data.cluster_id == CLUSTER[1])]
        self.training = add_features(cluster[cluster.timestamp < self.cutoff])[FEATURES].dropna()
        self.reference = cluster[cluster.timestamp >= self.cutoff]
        digest = hashlib.sha256(MODELS.read_bytes() + CSV.read_bytes()).hexdigest()
        self.run_id = "live-" + digest[:59]
        with engine.begin() as connection:
            connection.execute(sa.text("SELECT pg_advisory_xact_lock(71722501)"))
            schema.create_all(connection)
            connection.execute(insert(runs).values(run_id=self.run_id).on_conflict_do_nothing())
            connection.execute(insert(streams).values(run_id=self.run_id, position=0).on_conflict_do_nothing())

    def observation(self, position):
        if position < len(self.reference):
            return self.reference.iloc[position].to_dict()
        week, index = divmod(position - len(self.reference), 7 * SAMPLES_PER_DAY)
        row = synthetic_week(week).iloc[index].to_dict()
        row["timestamp"] = self.cutoff + pd.Timedelta(minutes=5 * position)
        return row

    def step(self):
        with self.engine.begin() as connection:
            # Lock the cursor until the reading, prediction and incident all commit.
            cursor = streams.c.run_id == self.run_id
            position = connection.scalar(sa.select(streams.c.position).where(cursor).with_for_update())
            row = self.observation(position)
            recent = sa.select(readings).where(readings.c.run_id == self.run_id).order_by(
                readings.c.timestamp.desc()).limit(WINDOW)
            history = list(connection.execute(recent).mappings())[::-1]
            window = pd.DataFrame([*self.seed, *history, row]).tail(WINDOW + 1)
            window = add_features(window[["timestamp", *METRICS]])
            key = dict(run_id=self.run_id, cloud_provider=CLUSTER[0], cluster_id=CLUSTER[1],
                       timestamp=row["timestamp"])
            connection.execute(readings.insert().values(**row, run_id=self.run_id, split="test"))
            score = None
            if window[FEATURES].iloc[-1].notna().all():
                scores = score_readings(self.model, window, window.index[-1:])
                score = float(scores.hybrid.iloc[0])
                reason = None
                if score > 0:
                    reason = explain_alerts(self.model, window, scores, self.training).iloc[0]
                connection.execute(predictions.insert().values(
                    **key, anomaly_score=score, predicted_anomaly=score > 0, alert_reason=reason,
                    forest_score=float(scores.forest.iloc[0]), rolling_z_margin=float(scores.rolling_z.iloc[0])))
                update_incident(connection, key, score)
            connection.execute(streams.update().where(cursor).values(position=position + 1, updated_at=sa.func.now()))
        return row["timestamp"], score


def update_incident(connection, key, score):
    active = sa.and_(incidents.c.run_id == key["run_id"], incidents.c.closed.is_(None))
    previous = connection.execute(sa.select(incidents).where(active)).one_or_none()
    tracker = IncidentTracker()
    if previous:
        tracker.active = Incident(previous.timestamp, previous.peak_score, previous.readings)
    transition = tracker.update(key["timestamp"], score)
    if transition == "opened":
        connection.execute(incidents.insert().values(**key, peak_score=score, readings=1))
    elif transition == "closed":
        connection.execute(incidents.update().where(active).values(closed=key["timestamp"]))
    elif tracker.active:
        connection.execute(incidents.update().where(active).values(
            readings=tracker.active.readings, peak_score=tracker.active.peak_score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=1, help="Seconds between observations")
    parser.add_argument("--count", type=int, help="Stop after this many new observations")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval < 0 or (args.count is not None and args.count < 1):
        parser.error("Use a nonnegative interval and positive count.")
    if not MODELS.exists():
        parser.error("Run python src/detect_anomalies.py first.")
    engine = database()
    try:
        monitor = Monitor(engine)
        count = 0
        while args.count is None or count < args.count:
            timestamp, score = monitor.step()
            print(timestamp, score, flush=True)
            count += 1
            if args.count is None or count < args.count:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("Paused. Restart to resume from PostgreSQL.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
