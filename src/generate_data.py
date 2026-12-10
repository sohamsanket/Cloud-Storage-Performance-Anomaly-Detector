"""Generate one week of synthetic cloud storage telemetry."""

from pathlib import Path

import numpy as np
import pandas as pd


SAMPLES_PER_DAY = 24 * 60 // 5
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "storage_metrics.csv"

# Each event starts at a different point in the week and lasts a few samples.
EVENTS = (
    (156, 3, "latency_spike"),
    (432, 6, "iops_drop"),
    (711, 9, "throughput_degradation"),
    (980, 4, "cpu_spike"),
    (1250, 5, "queue_depth_spike"),
    (1500, 24, "gradual_degradation"),
    (1812, 6, "workload_burst"),
)


def simulate_metrics(workload, rng):
    """Convert offered workload into storage metrics for one cluster."""
    # Completed operations level off once the cluster reaches capacity.
    served_load = np.minimum(workload, 1.0)
    overload = np.maximum(workload - 0.8, 0)
    iops = 12_000 * served_load * rng.normal(1.0, 0.025, len(workload))
    io_size_kib = rng.normal(32, 2, len(workload))
    return {
        "latency_ms": 2 + 3 * served_load + 60 * overload**2
        + rng.uniform(0, 0.5, len(workload)),
        "iops": iops,
        "throughput_mbps": iops * io_size_kib * 1024 * 8 / 1_000_000,
        "cpu_percent": np.clip(12 + 75 * served_load + rng.normal(0, 2, len(workload)), 0, 100),
        "queue_depth": 1 + 6 * served_load + 65 * overload
        + rng.uniform(0, 1, len(workload)),
    }


def generate_data(cloud_provider="aws", cluster_id="storage-01", seed=42, varied=False):
    """Return one cluster's telemetry with known anomaly labels."""
    rng = np.random.default_rng(seed)
    sample = np.arange(7 * SAMPLES_PER_DAY)
    daily_cycle = np.sin(2 * np.pi * (sample / SAMPLES_PER_DAY - 0.375))
    workload = np.clip(0.60 + 0.26 * daily_cycle + rng.normal(0, 0.04, len(sample)), 0.15, 0.97)

    events = EVENTS
    if varied:
        workload = np.clip(np.roll(workload, rng.integers(0, SAMPLES_PER_DAY))
                           * rng.uniform(0.85, 1.08), 0.15, 0.97)
        events = []
        for day, event_index in enumerate(rng.permutation(len(EVENTS))):
            _, duration, event = EVENTS[event_index]
            start = day * SAMPLES_PER_DAY + rng.integers(12, 240)
            events.append((start, max(1, round(duration * rng.uniform(0.5, 1.6))), event))

    metrics = simulate_metrics(workload, rng)
    data = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=len(sample), freq="5min", tz="UTC"),
        "cloud_provider": cloud_provider,
        "cluster_id": cluster_id,
        **metrics,
        "is_injected_anomaly": False,
        "anomaly_type": "normal",
    })

    for start, duration, event in events:
        rows = slice(start, start + duration - 1)  # pandas .loc includes both endpoints.
        if varied:
            baseline = data.loc[rows, list(metrics)].copy()
        if event == "latency_spike":
            data.loc[rows, "latency_ms"] += 25
        elif event == "iops_drop":
            data.loc[rows, ["iops", "throughput_mbps"]] *= 0.45
            data.loc[rows, "queue_depth"] += 10
        elif event == "throughput_degradation":
            data.loc[rows, "throughput_mbps"] *= 0.40
            data.loc[rows, "latency_ms"] *= 1.8
        elif event == "cpu_spike":
            data.loc[rows, "cpu_percent"] = rng.uniform(94, 100, duration)
        elif event == "queue_depth_spike":
            data.loc[rows, "queue_depth"] += 30
            data.loc[rows, "latency_ms"] *= 2
        elif event == "gradual_degradation":
            severity = np.linspace(0.10, 0.60, duration)
            data.loc[rows, "latency_ms"] *= 1 + 4 * severity
            data.loc[rows, "queue_depth"] += 30 * severity
            data.loc[rows, ["iops", "throughput_mbps"]] *= (1 - severity)[:, None]
        elif event == "workload_burst":
            burst = workload[start:start + duration] + 0.65
            for metric, values in simulate_metrics(burst, rng).items():
                data.loc[rows, metric] = values

        if varied:
            severity = rng.uniform(0.45, 1.0)
            data.loc[rows, list(metrics)] = baseline + severity * (data.loc[rows, list(metrics)] - baseline)
        data.loc[rows, "is_injected_anomaly"] = True
        data.loc[rows, "anomaly_type"] = event

    for metric in ("iops", "queue_depth"):
        data[metric] = data[metric].round().astype(int)
    return data.round({"latency_ms": 2, "throughput_mbps": 2, "cpu_percent": 2})


def main():
    data = generate_data()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(data):,} rows to {OUTPUT_PATH}")
    print(data["anomaly_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
