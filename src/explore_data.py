"""Validate and plot the Phase 1 five-minute storage telemetry."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/raw/storage_metrics.csv"
PLOT = ROOT / "reports/figures/storage_metrics.png"
METRICS = {
    "latency_ms": "Latency (ms)",
    "iops": "IOPS",
    "throughput_mbps": "Throughput (Mbps)",
    "cpu_percent": "CPU (%)",
    "queue_depth": "Queue depth",
}


def load_metrics(path):
    data = pd.read_csv(path)
    required = {"timestamp", "cloud_provider", "cluster_id", "anomaly_type",
                "is_injected_anomaly", *METRICS}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if data.empty or data[list(required)].isna().any().any():
        raise ValueError("Expected non-empty telemetry with no missing fields.")

    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="raise")
    for metric in METRICS:
        values = pd.to_numeric(data[metric], errors="raise")
        if not np.isfinite(values).all() or values.lt(0).any():
            raise ValueError(f"{metric} contains a negative or non-finite value.")
        data[metric] = values
    if data["cpu_percent"].gt(100).any():
        raise ValueError("CPU exceeds 100%.")
    if not data["is_injected_anomaly"].isin([True, False]).all():
        raise ValueError("Expected boolean injection flags.")
    if not data["is_injected_anomaly"].eq(data["anomaly_type"].ne("normal")).all():
        raise ValueError("Anomaly types and injection flags disagree.")

    clusters = ["cloud_provider", "cluster_id"]
    data = data.sort_values(clusters + ["timestamp"])
    gaps = data.groupby(clusters)["timestamp"].diff().dropna()
    if gaps.ne(pd.Timedelta(minutes=5)).any():
        raise ValueError("Duplicate timestamp or unexpected sampling interval.")
    return data


def plot_cluster(data, path):
    fig, axes = plt.subplots(5, 1, figsize=(13, 10), sharex=True, layout="constrained")
    flagged = data[data["is_injected_anomaly"]]
    for ax, (metric, label) in zip(axes, METRICS.items()):
        ax.plot(data["timestamp"], data[metric], color="#365e82", linewidth=0.85)
        ax.scatter(flagged["timestamp"], flagged[metric], color="#bd451b", s=11,
                   label="Injected event", zorder=3)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(loc="upper right")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[-1].set_xlabel("Time (UTC)")
    first = data.iloc[0]
    fig.suptitle(f"Storage performance  |  {first.cloud_provider} / {first.cluster_id}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    data = load_metrics(CSV)
    groups = data.groupby(["cloud_provider", "cluster_id"])
    for number, (cluster, rows) in enumerate(groups, start=1):
        print(f"{cluster}: {len(rows):,} validated readings")
        print(rows[list(METRICS)].describe().round(2).to_string())
        print(rows["anomaly_type"].value_counts().to_string())
        path = PLOT if len(groups) == 1 else PLOT.with_stem(f"storage_metrics_{number}")
        plot_cluster(rows, path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
