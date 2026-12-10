"""Regression checks for the five phases. Run with unittest discovery."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import visualize
from detect_anomalies import detect
from explore_data import load_metrics
from feature_engineering import FEATURES, add_features
from generate_data import generate_data


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate_data()
        cls.rows, cls.metrics = detect(cls.data)

    def test_generation(self):
        data = self.data
        pd.testing.assert_frame_equal(data, generate_data())
        self.assertEqual(len(data), 2016)
        self.assertEqual(data.is_injected_anomaly.sum(), 57)
        self.assertEqual(data.loc[data.is_injected_anomaly, "anomaly_type"].nunique(), 7)
        normal = data[~data.is_injected_anomaly]
        self.assertGreater(normal.iops.corr(normal.throughput_mbps), 0.9)

    def test_validation(self):
        sample = self.data.head(10)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            sample.iloc[::-1].to_csv(path, index=False)
            self.assertTrue(load_metrics(path).timestamp.is_monotonic_increasing)
            for invalid in [sample.drop(columns="iops"), sample.assign(iops=float("nan")),
                            sample.assign(cpu_percent=101), sample.drop(index=2),
                            pd.concat([sample, sample.tail(1)]), sample.assign(anomaly_type="spike")]:
                with self.subTest(columns=list(invalid.columns), rows=len(invalid)):
                    invalid.to_csv(path, index=False)
                    with self.assertRaises(ValueError):
                        load_metrics(path)

    def test_features_use_only_available_history(self):
        data = self.data
        short = add_features(data.head(30))
        pd.testing.assert_frame_equal(short[FEATURES], self.rows.head(30)[FEATURES])
        self.assertTrue(short.latency_ms_prior_mean.iloc[:6].isna().all())
        self.assertAlmostEqual(short.latency_ms_prior_mean.iloc[6], data.latency_ms.iloc[:6].mean())
        self.assertAlmostEqual(short.latency_prior_std.iloc[6], data.latency_ms.iloc[:6].std())
        zero = data.head(10).copy()
        zero.loc[6, "iops"] = 0
        features = add_features(zero)
        self.assertTrue(pd.isna(features.loc[6, "latency_per_1000_iops"]))
        self.assertTrue(pd.isna(features.loc[7, "iops_pct_change"]))

    def test_held_out_predictions_and_evaluation(self):
        train = self.rows[self.rows.split == "train"]
        test = self.rows[self.rows.split == "test"]
        self.assertLess(train.timestamp.max(), test.timestamp.min())
        self.assertTrue(train.anomaly_score.isna().all())
        self.assertEqual(test.anomaly_score.count(), 1152)
        alerts = test.predicted_anomaly
        truth = test.is_injected_anomaly
        self.assertTrue(alerts.eq(test.anomaly_score > 0).all())
        report = self.metrics[-1]
        tp = (alerts & truth).sum()
        self.assertEqual(report["true_positive"], tp)
        self.assertEqual(report["false_positive"], (alerts & ~truth).sum())
        self.assertEqual(report["false_negative"], (~alerts & truth).sum())
        self.assertAlmostEqual(report["precision"], tp / alerts.sum())
        self.assertAlmostEqual(report["recall"], tp / truth.sum())
        relabeled, _ = detect(self.data.assign(is_injected_anomaly=False, anomaly_type="normal"))
        pd.testing.assert_series_equal(relabeled.anomaly_score, self.rows.anomaly_score)

    def test_hybrid_alerts_and_reasons(self):
        test = self.rows[self.rows.split == "test"]
        alerts = (test.forest_score > 0) | (test.rolling_z_margin > 0)
        self.assertTrue(test.predicted_anomaly.eq(alerts).all())
        self.assertTrue(test.alert_reason.ne("").eq(alerts).all())
        cpu = test[test.anomaly_type == "cpu_spike"]
        self.assertIn("cpu_percent", cpu.alert_reason.iloc[0])
        self.assertLess(cpu.forest_score.iloc[0], 0)

    def test_varied_scenarios(self):
        first = generate_data(seed=101, varied=True)
        second = generate_data(seed=102, varied=True)
        pd.testing.assert_frame_equal(first, generate_data(seed=101, varied=True))
        self.assertEqual(first.anomaly_type.nunique(), 8)
        self.assertFalse(first.is_injected_anomaly.equals(second.is_injected_anomaly))

    def test_detection_chart(self):
        test = self.rows[self.rows.split == "test"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv = root / "predictions.csv"
            self.rows.to_csv(csv, index=False)
            with patch.object(visualize, "ROOT", root), patch.object(visualize, "RESULT", csv), patch.object(
                Figure, "savefig", autospec=True, side_effect=Figure.savefig
            ) as save:
                visualize.main()
                fig = save.call_args.args[0]
                self.assertEqual(len(fig.axes), 6)
                for ax in fig.axes:
                    injected, detected = ax.collections
                    self.assertEqual(len(injected.get_offsets()), test.is_injected_anomaly.sum())
                    self.assertEqual(len(detected.get_offsets()), test.predicted_anomaly.sum())
                self.assertEqual(list(fig.axes[-1].lines[-1].get_ydata()), [0, 0])
            image = plt.imread(root / "reports/figures/detections.png")
            self.assertGreater(image.max(), image.min())
