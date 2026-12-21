"""Architecture rule 7's check: a tick's work grows with the orders, jobs and machines in play,
so the large plant (5,000 SKUs) runs in seconds, with its history."""

import os
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path

from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from tests.test_history import queue_new_orders

ROOT = Path(__file__).resolve().parents[1]


class TestLargePlant(unittest.TestCase):
    def test_three_ticks_with_a_job_for_every_new_order_and_history_take_under_15_seconds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "plant.db")
            start = time.perf_counter()
            plant = EmulatedPlant(
                load(ROOT / "configs" / "large.toml"), seed=0, history=History(path)
            )
            for _ in range(3):
                queue_new_orders(plant)
                plant.tick()
            elapsed = time.perf_counter() - start

            with closing(sqlite3.connect(path)) as conn:
                sql = "SELECT COUNT(*) FROM {}"
                tables = ("ticks", "family_ticks", "machine_ticks", "jobs")
                counts = {table: conn.execute(sql.format(table)).fetchone()[0] for table in tables}
        self.assertLess(elapsed, 15)
        self.assertEqual(counts["ticks"], 3)
        self.assertEqual((counts["family_ticks"], counts["machine_ticks"]), (300, 60))
        self.assertGreater(counts["jobs"], 20)


if __name__ == "__main__":
    unittest.main()
