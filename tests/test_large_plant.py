"""A tick's work grows with the orders, jobs and machines in play, not with the square of
anything, so the large plant (5,000 SKUs) runs in seconds, with its history."""

import os
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path

from digital_factory.decision_log import DecisionLog
from digital_factory.evaluation.runner import run_planner
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.policies.registry import make_planner

ROOT = Path(__file__).resolve().parents[1]


class TestLargePlant(unittest.TestCase):
    def test_three_ticks_of_earliest_due_with_history_take_under_15_seconds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "plant.db")
            start = time.perf_counter()
            config = load(ROOT / "configs" / "large.toml")
            plant = EmulatedPlant(config, seed=0, history=History(path))
            planner = make_planner("earliest_due", config)
            snapshot = run_planner(plant, planner, 3, DecisionLog(path))
            elapsed = time.perf_counter() - start

            with closing(sqlite3.connect(path)) as conn:
                sql = "SELECT COUNT(*) FROM {}"
                tables = ("ticks", "family_ticks", "machine_ticks", "jobs", "decisions")
                counts = {table: conn.execute(sql.format(table)).fetchone()[0] for table in tables}
        self.assertLess(elapsed, 15)
        self.assertEqual((counts["ticks"], counts["decisions"]), (3, 3))
        self.assertEqual((counts["family_ticks"], counts["machine_ticks"]), (120, 60))
        self.assertGreater(counts["jobs"], 20)
        unassigned = [o.id for o in snapshot.orders if o.job is None and o.placed_at < 3]
        self.assertEqual(unassigned, [])  # only the orders that arrived after the last plan


if __name__ == "__main__":
    unittest.main()
