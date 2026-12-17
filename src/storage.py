"""Persist a completed detector run atomically in PostgreSQL."""

import hashlib
import io
import os
from pathlib import Path

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert

from incidents import IncidentTracker

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "data/processed/storage_predictions.csv"
schema = sa.MetaData()
utc_time = sa.DateTime(timezone=True)
runs = sa.Table(
    "storage_runs", schema,
    sa.Column("run_id", sa.String(64), primary_key=True),
    sa.Column("created_at", utc_time, nullable=False, server_default=sa.func.now()),
)


def reading_key():
    return [
        sa.Column("run_id", sa.String(64), sa.ForeignKey(runs.c.run_id), primary_key=True),
        sa.Column("cloud_provider", sa.Text, primary_key=True),
        sa.Column("cluster_id", sa.Text, primary_key=True),
        sa.Column("timestamp", utc_time, primary_key=True),
    ]


readings = sa.Table(
    "storage_readings", schema, *reading_key(),
    sa.Column("latency_ms", sa.Float, nullable=False),
    sa.Column("iops", sa.Float, nullable=False),
    sa.Column("throughput_mbps", sa.Float, nullable=False),
    sa.Column("cpu_percent", sa.Float, nullable=False),
    sa.Column("queue_depth", sa.Integer, nullable=False),
    sa.Column("is_injected_anomaly", sa.Boolean, nullable=False),
    sa.Column("anomaly_type", sa.Text, nullable=False),
    sa.Column("split", sa.Text, nullable=False),
    sa.CheckConstraint("cpu_percent BETWEEN 0 AND 100"),
    sa.CheckConstraint("latency_ms >= 0 AND iops >= 0 AND throughput_mbps >= 0 AND queue_depth >= 0"),
    sa.CheckConstraint("split IN ('train', 'test')"),
)
keys = list(readings.primary_key.columns.keys())
predictions = sa.Table(
    "storage_predictions", schema, *reading_key(),
    sa.ForeignKeyConstraint(keys, list(readings.primary_key.columns)),
    sa.Column("anomaly_score", sa.Float, nullable=False),
    sa.Column("predicted_anomaly", sa.Boolean, nullable=False),
    sa.Column("forest_score", sa.Float),
    sa.Column("rolling_z_margin", sa.Float),
    sa.Column("alert_reason", sa.Text),
    sa.CheckConstraint("predicted_anomaly = (anomaly_score > 0)"),
)
incidents = sa.Table(
    "storage_incidents", schema, *reading_key(),
    sa.ForeignKeyConstraint(keys, list(predictions.primary_key.columns)),
    sa.Column("closed", utc_time),
    sa.Column("peak_score", sa.Float, nullable=False),
    sa.Column("readings", sa.Integer, nullable=False),
    sa.CheckConstraint("peak_score > 0 AND readings > 0"),
    sa.CheckConstraint("closed IS NULL OR closed > timestamp"),
)


def database():
    url = os.environ.get("STORAGE_DATABASE_URL")
    if not url:
        raise ValueError("Set STORAGE_DATABASE_URL to a PostgreSQL URL or local.")
    if url == "local":
        from pgserver import get_server
        url = get_server(Path.home() / ".storage-anomaly-pg").get_uri()
    parsed = sa.engine.make_url(url)
    if parsed.get_backend_name() != "postgresql":
        raise ValueError("Expected a PostgreSQL database.")
    return sa.create_engine(parsed.set(drivername="postgresql+psycopg"))


def store_run(engine, path=RESULT):
    content = path.read_bytes()
    run_id = hashlib.sha256(content).hexdigest()
    data = pd.read_csv(io.BytesIO(content), dtype={"cloud_provider": str, "cluster_id": str,
                                                  "predicted_anomaly": "boolean"})
    if data.empty:
        raise ValueError("Cannot import an empty run.")
    data["timestamp"] = pd.to_datetime(data.timestamp, utc=True, errors="raise")
    data["run_id"] = run_id
    data = data.sort_values(keys)
    if data.predicted_anomaly.isna().ne(data.anomaly_score.isna()).any():
        raise ValueError("Every score must have a corresponding alert decision.")
    scored = data[data.anomaly_score.notna()]
    if scored.split.ne("test").any():
        raise ValueError("Predictions must belong to the test period.")

    with engine.begin() as connection:
        # Serialize first-time schema creation and duplicate imports.
        connection.execute(sa.text("SELECT pg_advisory_xact_lock(71722501)"))
        schema.create_all(connection)
        statement = insert(runs).values(run_id=run_id).on_conflict_do_nothing()
        if connection.scalar(statement.returning(runs.c.run_id)) is None:
            return run_id
        connection.execute(readings.insert(), data[readings.c.keys()].to_dict("records"))
        if not scored.empty:
            values = scored.reindex(columns=predictions.c.keys()).astype(object)
            connection.execute(predictions.insert(), values.where(values.notna(), None).to_dict("records"))

        records = []
        for (provider, cluster), group in data.groupby(["cloud_provider", "cluster_id"]):
            tracker = IncidentTracker()
            for row in group.itertuples():
                tracker.update(row.timestamp, row.anomaly_score)
            for item in tracker.incidents:
                records.append(dict(run_id=run_id, cloud_provider=provider, cluster_id=cluster,
                                    timestamp=item.start, closed=item.closed,
                                    peak_score=item.peak_score, readings=item.readings))
        if records:
            connection.execute(incidents.insert(), records)
    return run_id


def read_run(engine, run_id):
    columns = [column for column in predictions.c if column.name not in keys]
    joined = readings.outerjoin(predictions, sa.and_(*(readings.c[k] == predictions.c[k] for k in keys)))
    query = sa.select(readings, *columns).select_from(joined).where(readings.c.run_id == run_id)
    return pd.read_sql(query.order_by(readings.c.timestamp), engine, parse_dates={"timestamp": {"utc": True}})


if __name__ == "__main__":
    engine = database()
    run_id = store_run(engine)
    print(f"Run {run_id}")
    with engine.connect() as connection:
        for table in (readings, predictions, incidents):
            count = connection.scalar(sa.select(sa.func.count()).select_from(table).where(table.c.run_id == run_id))
            print(f"{table.name}: {count}")


# Live runs share the historical tables and have a separate progress record.
streams = sa.Table(
    "storage_streams", schema,
    sa.Column("run_id", sa.ForeignKey(runs.c.run_id), primary_key=True),
    sa.Column("position", sa.Integer, nullable=False),
    sa.Column("updated_at", utc_time, nullable=False, server_default=sa.func.now()),
)
