"""Build causal features from one cluster's five-minute readings."""

import numpy as np

from explore_data import METRICS

WINDOW = 6
ROLLING = ["latency_ms", "iops", "throughput_mbps", "queue_depth"]
FEATURES = [
    *METRICS, *(f"{metric}_prior_mean" for metric in ROLLING),
    "latency_prior_std", "iops_pct_change", "throughput_mbps_pct_change",
    "latency_per_1000_iops",
]


def add_features(rows):
    rows = rows.sort_values("timestamp").copy()
    history = rows[ROLLING].shift(1).rolling(WINDOW)
    for metric in ROLLING:
        rows[f"{metric}_prior_mean"] = history[metric].mean()
    rows["latency_prior_std"] = history["latency_ms"].std()
    for metric in ["iops", "throughput_mbps"]:
        previous = rows[metric].shift(1).replace(0, np.nan)
        rows[f"{metric}_pct_change"] = 100 * (rows[metric] - previous) / previous
    rows["latency_per_1000_iops"] = 1000 * rows["latency_ms"] / rows["iops"].replace(0, np.nan)
    return rows
