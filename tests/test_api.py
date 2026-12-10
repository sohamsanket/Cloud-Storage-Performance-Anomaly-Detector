"""Exercise HTTP responses against an isolated PostgreSQL database."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import sqlalchemy as sa
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from api import app
from storage import RESULT, store_run

try:
    import pgserver
except ImportError:
    pgserver = None


@unittest.skipUnless(pgserver, "Install pgserver to run API integration tests")
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        server = pgserver.get_server(Path(folder.name) / "postgres")
        cls.addClassCleanup(server.cleanup)
        url = sa.engine.make_url(server.get_uri()).set(drivername="postgresql+psycopg")
        engine = sa.create_engine(url)
        override = patch("api.database", return_value=engine)
        override.start()
        cls.addClassCleanup(override.stop)
        client = TestClient(app)
        cls.client = client.__enter__()
        cls.addClassCleanup(client.__exit__, None, None, None)
        cls.original = store_run(engine)
        source = pd.read_csv(RESULT)
        burst = source[source.anomaly_type == "workload_burst"].copy()
        burst["cluster_id"] = "other"
        path = Path(folder.name) / "burst.csv"
        burst.to_csv(path, index=False)
        cls.newest = store_run(engine, path)

    def test_health_and_runs(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/runs?limit=1").json()[0]["run_id"], self.newest)
        self.assertEqual(self.client.get("/runs?offset=1").json()[0]["run_id"], self.original)
        self.assertEqual(self.client.post("/runs").status_code, 405)

    def test_metrics(self):
        params = {"start": "2026-01-07T07:05:00Z", "end": "2026-01-07T07:15:00Z",
                  "cloud_provider": "aws", "cluster_id": "other"}
        page = self.client.get("/metrics", params=params).json()
        self.assertEqual(len(page), 2)
        self.assertEqual(pd.Timestamp(page[0]["timestamp"]), pd.Timestamp("2026-01-07T07:10Z"))
        self.assertEqual(self.client.get("/metrics?cluster_id=storage-01").json(), [])

    def test_predictions_and_incidents(self):
        params = {"run_id": self.original, "alerts_only": True}
        alerts = self.client.get("/predictions", params=params).json()
        self.assertEqual(len(alerts), 37)
        self.assertTrue(all(row["predicted_anomaly"] and row["alert_reason"] for row in alerts))
        self.assertEqual(self.client.get("/incidents", params={
            "run_id": self.original, "open_only": True}).json(), [])
        active = self.client.get("/incidents?open_only=true").json()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["readings"], 6)
        self.assertIsNone(active[0]["closed"])

    def test_invalid_queries(self):
        for query in ["limit=0", "limit=1001", "offset=-1", "start=2026-01-04T01:00",
                      "start=2026-01-04T01:00Z&end=2026-01-04T00:00Z"]:
            self.assertEqual(self.client.get("/metrics?" + query).status_code, 422)
        self.assertEqual(self.client.get("/metrics?run_id=unknown").status_code, 404)
