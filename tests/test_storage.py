"""Run PostgreSQL integration tests in a disposable database with pgserver."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import sqlalchemy as sa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from storage import RESULT, incidents, predictions, read_run, readings, runs, store_run

try:
    import pgserver
except ImportError:
    pgserver = None


@unittest.skipUnless(pgserver, "Install pgserver to run PostgreSQL integration tests")
class StorageTests(unittest.TestCase):
    def test_round_trip_and_rollback(self):
        with tempfile.TemporaryDirectory() as folder:
            server = pgserver.get_server(Path(folder) / "postgres")
            url = sa.engine.make_url(server.get_uri()).set(drivername="postgresql+psycopg")
            engine = sa.create_engine(url)
            try:
                original = store_run(engine)
                self.assertEqual(store_run(engine), original)
                loaded = read_run(engine, original)
                self.assertEqual(len(loaded), 2016)
                self.assertEqual(loaded.anomaly_score.count(), 1152)
                self.assertEqual(str(loaded.timestamp.dt.tz), "UTC")
                self.assertTrue(loaded.loc[loaded.split == "train", "predicted_anomaly"].isna().all())
                source = pd.read_csv(RESULT)
                pd.testing.assert_series_equal(loaded.anomaly_score, source.anomaly_score)
                with engine.connect() as connection:
                    self.assertEqual(connection.scalar(sa.select(sa.func.count()).select_from(incidents)), 5)

                path = Path(folder) / "modified.csv"
                sample = source[source.anomaly_type == "workload_burst"].copy()
                sample["cluster_id"] = "second"
                pd.concat([sample, sample.assign(cluster_id="third")]).to_csv(path, index=False)
                modified = store_run(engine, path)
                self.assertNotEqual(modified, original)
                with engine.connect() as connection:
                    active = connection.execute(sa.select(incidents).where(incidents.c.run_id == modified)).all()
                    self.assertEqual(len(active), 2)
                    self.assertTrue(all(item.closed is None and item.readings == 6 for item in active))

                sample["predicted_anomaly"] = False
                sample.to_csv(path, index=False)
                with self.assertRaises(sa.exc.IntegrityError):
                    store_run(engine, path)
                with engine.connect() as connection:
                    for table, count in [(runs, 2), (readings, 2028), (predictions, 1164), (incidents, 7)]:
                        self.assertEqual(connection.scalar(sa.select(sa.func.count()).select_from(table)), count)
            finally:
                engine.dispose()
                server.cleanup()
