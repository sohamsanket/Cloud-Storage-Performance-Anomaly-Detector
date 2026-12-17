"""Inspect the reference replay at any five-minute observation."""

import os
from dataclasses import asdict
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

from incidents import IncidentTracker

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"latency_ms": "Latency (ms)", "iops": "IOPS", "throughput_mbps": "Throughput (Mbps)",
          "cpu_percent": "CPU (%)", "queue_depth": "Queue depth"}

st.set_page_config(page_title="Storage incident monitor", layout="wide")
st.title("Storage incident monitor")


@st.fragment(run_every=2)
def live_view():
    endpoint = os.environ.get("STORAGE_API_URL", "http://127.0.0.1:8018").rstrip("/")
    try:
        response = httpx.get(f"{endpoint}/live", timeout=3)
        if response.status_code == 404:
            st.info("Waiting for telemetry. Start the monitoring worker and check the API version.")
            return
        response.raise_for_status()
    except httpx.HTTPError:
        st.error("Live API unavailable. Retrying in two seconds.")
        return

    snapshot = response.json()
    data = pd.DataFrame(snapshot["history"]).iloc[::-1]
    data["timestamp"] = pd.to_datetime(data.timestamp, utc=True)
    current = data.iloc[-1]
    age = max(0, int((pd.Timestamp.now(tz="UTC") - pd.Timestamp(snapshot["updated_at"])).total_seconds()))
    st.caption(f"SIMULATION  /  {current.cloud_provider}  /  {current.cluster_id}   ·   "
               f"{snapshot['position']:,} readings   ·   Last update {age}s ago")
    if age > 10:
        st.warning("No new reading in ten seconds. Showing the last saved state.")
    events = pd.DataFrame(snapshot["incidents"])
    if not events.empty:
        events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
        events["closed"] = pd.to_datetime(events.closed, utc=True)
    if not events.empty and pd.isna(events.closed.iloc[0]):
        active = events.iloc[0]
        st.error(f"Incident open since {active.timestamp:%b %d %H:%M UTC} · "
                 f"flagged readings {active.readings} · peak score {active.peak_score:.3f}")
    elif pd.isna(current.anomaly_score):
        st.warning("Latest reading could not be scored.")
    else:
        st.success("No active incident")
    if current.alert_reason:
        st.write("Alert evidence", current.alert_reason)
    st.subheader(f"Simulated time · {current.timestamp:%b %d, %H:%M UTC}")
    for column, (metric, label) in zip(st.columns(len(LABELS)), LABELS.items()):
        column.metric(label, f"{current[metric]:,.2f}")
    options = {**LABELS, "anomaly_score": "Anomaly score"}
    metric = st.selectbox("Recent history", list(options), format_func=options.get, key="live_metric")
    st.line_chart(data.set_index("timestamp")[[metric]], y_label=options[metric])
    st.subheader("Recent incidents")
    if events.empty:
        st.write("No incidents recorded yet.")
    else:
        st.dataframe(events[["timestamp", "closed", "peak_score", "readings"]].rename(
            columns={"timestamp": "opened"}), hide_index=True)


mode = st.sidebar.radio("View", ["Replay", "Live"], index=1 if os.getenv("STORAGE_API_URL") else 0)
if mode == "Live":
    live_view()
    st.stop()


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
