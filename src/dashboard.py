"""Inspect the reference replay at any five-minute observation."""

import os
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from incidents import IncidentTracker

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"latency_ms": "Latency (ms)", "iops": "IOPS", "throughput_mbps": "Throughput (Mbps)",
          "cpu_percent": "CPU (%)", "queue_depth": "Queue depth"}

st.set_page_config(page_title="Storage incident monitor", layout="wide")
st.title("Storage incident monitor")


@st.cache_data
def load_readings(path, modified):
    data = pd.read_csv(path, parse_dates=["timestamp"])
    return data[data.split == "test"].sort_values("timestamp")


if os.environ.get("STORAGE_DATABASE_URL"):
    import sqlalchemy as sa
    from storage import database, read_run, runs

    engine = st.cache_resource(database)()
    if not sa.inspect(engine).has_table(runs.name):
        st.info("Run python src/storage.py to import a detector run.")
        st.stop()
    with engine.connect() as connection:
        saved = connection.execute(sa.select(runs).order_by(runs.c.created_at.desc())).all()
    if not saved:
        st.info("No runs have been imported yet.")
        st.stop()
    labels = {row.run_id: f"{row.created_at:%Y-%m-%d %H:%M} · {row.run_id[:8]}" for row in saved}
    selected = st.sidebar.selectbox("PostgreSQL run", list(labels), format_func=labels.get)
    data = read_run(engine, selected)
    data = data[data.split == "test"]
else:
    path = ROOT / "data/processed/storage_predictions.csv"
    if not path.exists():
        st.info("Run python src/detect_anomalies.py to generate the replay readings.")
        st.stop()
    data = load_readings(path, path.stat().st_mtime_ns)
if data.empty:
    st.info("No test readings in this run.")
    st.stop()
groups = data.groupby(["cloud_provider", "cluster_id"])
key = st.sidebar.selectbox("Storage cluster", list(groups.groups), format_func=" / ".join)
rows = groups.get_group(key).reset_index(drop=True)
times = rows.timestamp.tolist()
now = st.select_slider("Replay time (UTC)", options=times, value=times[-1],
                       format_func=lambda t: t.strftime("%b %d %H:%M"))
visible = rows[rows.timestamp <= now]
tracker = IncidentTracker()
for row in visible.itertuples():
    tracker.update(row.timestamp, row.anomaly_score)

incident = tracker.active
if incident:
    st.warning(f"Active incident · opened {incident.start:%b %d at %H:%M UTC} · "
               f"{incident.readings} flagged readings · peak score {incident.peak_score:.3f}")
else:
    st.success("No active incident at this replay time.")

# During an incident, keep the baseline anchored before the first alert.
anchor = incident.start if incident else now
baseline = rows[rows.timestamp < anchor].tail(6)
latest = visible.iloc[-1]
if incident and "alert_reason" in visible:
    reasons = visible.loc[visible.timestamp >= incident.start, "alert_reason"].dropna()
    if not reasons.empty:
        st.write("Latest alert evidence", reasons.iloc[-1])
st.caption("Changes are relative to the preceding 30-minute mean, anchored at incident start while active.")
for column, (metric, label) in zip(st.columns(len(LABELS)), LABELS.items()):
    change = None if baseline.empty else f"{latest[metric] - baseline[metric].mean():+,.2f}"
    column.metric(label, f"{latest[metric]:,.2f}", delta=change, delta_color="off")

metric = st.selectbox("Metric history", list(LABELS), format_func=LABELS.get)
st.line_chart(visible.set_index("timestamp")[[metric]].tail(288), y_label=LABELS[metric])
st.subheader("Incident history")
if tracker.incidents:
    st.dataframe(pd.DataFrame(asdict(item) for item in reversed(tracker.incidents)), hide_index=True)
else:
    st.write("No incidents recorded through this reading.")
