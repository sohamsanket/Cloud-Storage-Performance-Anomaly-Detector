"""Overlay detections and injected events on the held-out timeline."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from detect_anomalies import RESULT
from explore_data import METRICS, ROOT


def main():
    data = pd.read_csv(RESULT, parse_dates=["timestamp"], dtype={"predicted_anomaly": "boolean"})
    scored = data.dropna(subset=["anomaly_score"])
    groups = scored.groupby(["cloud_provider", "cluster_id"])
    for number, ((provider, cluster), rows) in enumerate(groups, start=1):
        injected = rows[rows["is_injected_anomaly"]]
        detected = rows[rows["predicted_anomaly"]]
        fig, axes = plt.subplots(6, 1, figsize=(13, 11), sharex=True, layout="constrained")
        for ax, (metric, label) in zip(axes, {**METRICS, "anomaly_score": "Anomaly score"}.items()):
            ax.plot(rows.timestamp, rows[metric], color="#456783", linewidth=0.85)
            ax.scatter(injected.timestamp, injected[metric], s=34, facecolors="none",
                       edgecolors="#c85810", label="Injected", zorder=3)
            ax.scatter(detected.timestamp, detected[metric], s=12, marker="x",
                       color="#622773", label="Detected", zorder=4)
            ax.set_ylabel(label)
        axes[0].legend(loc="upper right", ncol=2)
        axes[-1].axhline(0, color="black", linestyle="--", linewidth=0.8)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
        axes[-1].set_xlabel("Time (UTC)")
        fig.suptitle(f"Held-out storage telemetry  |  {provider} / {cluster}")
        path = ROOT / "reports/figures/detections.png"
        if len(groups) > 1:
            path = path.with_stem(f"detections_{number}")
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
