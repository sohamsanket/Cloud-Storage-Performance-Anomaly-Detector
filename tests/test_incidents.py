"""Exercise incident transitions and the reference workload burst."""

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from incidents import IncidentTracker


class IncidentTests(unittest.TestCase):
    def test_wait_for_normal_to_close(self):
        tracker = IncidentTracker()
        times = pd.date_range("2026-01-01", periods=5, freq="5min", tz="UTC")
        changes = [tracker.update(t, score) for t, score in zip(times, [0.1, None, 0.2, 0, 0.3])]
        self.assertEqual(changes, ["opened", None, None, "closed", "opened"])
        first, second = tracker.incidents
        self.assertEqual((first.start, first.closed, first.peak_score, first.readings),
                         (times[0], times[3], 0.2, 2))
        self.assertIs(tracker.active, second)

    def test_burst_is_one_incident(self):
        data = pd.read_csv(ROOT / "data/processed/storage_predictions.csv", parse_dates=["timestamp"])
        tracker = IncidentTracker()
        starts = []
        for row in data[data.split == "test"].itertuples():
            tracker.update(row.timestamp, row.anomaly_score)
            if row.anomaly_type == "workload_burst":
                self.assertIsNotNone(tracker.active)
                starts.append(tracker.active.start)
        self.assertEqual(len(starts), 6)
        self.assertEqual(len(set(starts)), 1)
        burst = next(item for item in tracker.incidents if item.start == starts[0])
        self.assertEqual(burst.start, data[data.anomaly_type == "workload_burst"].timestamp.min())
        normal = data[(data.timestamp > burst.start) & (data.anomaly_score <= 0)].iloc[0]
        self.assertEqual(burst.closed, normal.timestamp)
