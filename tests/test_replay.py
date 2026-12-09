"""Compare streaming and batch decisions for the entire held-out period."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from detect_anomalies import detect
from generate_data import generate_data
from replay import replay


class ReplayTests(unittest.TestCase):
    def test_stream_matches_batch(self):
        data = generate_data()
        models = {}
        batch, _ = detect(data, models)
        expected = batch[batch["split"] == "test"]
        actual = list(replay(iter(data.to_dict("records")), models))
        times, clusters, scores = zip(*actual)
        self.assertEqual(list(times), expected.timestamp.tolist())
        self.assertEqual(set(clusters), {("aws", "storage-01")})
        np.testing.assert_allclose(scores, expected.anomaly_score, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(np.array(scores) > 0, expected.predicted_anomaly)
