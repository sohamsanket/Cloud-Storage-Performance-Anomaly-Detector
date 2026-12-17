"""Check live scoring, restart boundaries and API snapshots in PostgreSQL."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
import sqlalchemy as sa
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from api import app
from detect_anomalies import detect
from explore_data import CSV, load_metrics
from monitor import Monitor
from storage import readings

try:
    import pgserver
except ImportError:
    pgserver = None


@unittest.skipUnless(pgserver, "Install pgserver to test live monitoring")
class MonitorTests(unittest.TestCase):
    def test_resume_and_live_snapshot(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        server = pgserver.get_server(Path(folder.name) / "postgres")
        self.addCleanup(server.cleanup)
        url = sa.engine.make_url(server.get_uri()).set(drivername="postgresql+psycopg")
        engine = sa.create_engine(url)
        models = {}
        batch, _ = detect(load_metrics(CSV), models)
        model_path = Path(folder.name) / "models.joblib"
        joblib.dump(models, model_path)
        with patch("api.database", return_value=engine), patch("monitor.MODELS", model_path), TestClient(app) as client:
            self.assertEqual(client.get("/live").status_code, 404)
            worker = Monitor(engine)
            self.assertEqual(client.get("/live").status_code, 404)
            for expected in batch[batch.split == "test"].head(116).itertuples():
                timestamp, score = worker.step()
                self.assertEqual(timestamp, expected.timestamp)
                self.assertAlmostEqual(score, expected.anomaly_score)
            with patch("monitor.update_incident", side_effect=RuntimeError("interrupted")):
                with self.assertRaises(RuntimeError):
                    worker.step()
            self.assertEqual(client.get("/live").json()["position"], 116)
            Monitor(engine).step()
            active = client.get("/live?limit=1").json()
            self.assertEqual(active["position"], 117)
            self.assertEqual(len(active["history"]), 1)
            self.assertIn("cpu_percent", active["history"][0]["alert_reason"])
            self.assertIsNone(active["incidents"][0]["closed"])
            Monitor(engine).step()
            closed = client.get("/live").json()
            self.assertEqual(closed["incidents"][0]["closed"], closed["history"][0]["timestamp"])
            with engine.connect() as connection:
                self.assertEqual(connection.scalar(sa.select(sa.func.count()).select_from(readings)), 118)
            boundary = len(worker.reference)
            for position in (boundary, boundary + 2016):
                before = worker.observation(position - 1)
                after = worker.observation(position)
                self.assertEqual(after["timestamp"] - before["timestamp"], pd.Timedelta(minutes=5))
