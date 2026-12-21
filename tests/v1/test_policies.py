"""Tests for the benchmark rules and their runner, on a seeded simple plant over 24 ticks."""

import os
import tempfile
import unittest

from digital_factory.v1.decision_log import DecisionLog
from digital_factory.v1.evaluation.runner import run_policy
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.history import History
from digital_factory.v1.policies.rules import POLICIES

SEED = 0
TICKS = 24


class WatchedPlant(EmulatedPlant):
    """An emulated plant that keeps its state just before each tick: after the rule acted."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.before_tick = []

    def tick(self):
        self.before_tick.append(self.snapshot())
        super().tick()


class TestBenchmarkRules(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def run_rule(self, name, run="a"):
        """Run a rule on a fresh seeded plant; return the plant, its final state and its log."""
        path = os.path.join(self.dir, f"{name}-{run}.db")
        plant = WatchedPlant(seed=SEED, history=History(path))
        log = DecisionLog(path)
        final = run_policy(plant, POLICIES[name], TICKS, log)
        return plant, final, log.read()

    def test_idle_loses_exactly_the_running_cost_of_every_tick(self):
        plant, final, rows = self.run_rule("idle")

        config = plant.config
        self.assertEqual(final.cash, config.starting_cash - TICKS * config.running_cost_per_tick)
        self.assertEqual(len(rows), TICKS)
        self.assertTrue(all(row["actions"] == [] for row in rows))
        self.assertEqual(
            (rows[0]["who"], rows[0]["mode"], rows[0]["prompt"]), ("rule:idle", "closed-loop", None)
        )

    def test_max_production_keeps_the_line_full_while_cash_allows(self):
        plant, _, rows = self.run_rule("max_production")

        capacity = plant.machine.capacity
        unit_cost = plant.product.unit_cost
        for state in plant.before_tick:
            (line,) = state.machines
            # Full, or the cash left after the rule acted doesn't pay for one more unit.
            self.assertTrue(line.in_production == capacity or state.cash < unit_cost, state)
        self.assertEqual(plant.before_tick[0].machines[0].in_production, capacity)
        self.assertTrue(all(action["ok"] for row in rows for action in row["actions"]))

    def test_match_forecast_never_starts_more_than_the_forecast_for_the_readiness_tick(self):
        plant, _, rows = self.run_rule("match_forecast")

        started_any = False
        for row in rows:
            ready = row["tick"] + plant.product.job_duration
            demand = row["forecast"][str(ready)]["unit"]["demand"]
            starts = [a for a in row["actions"] if a["kind"] == "start_job"]
            started = sum(a["args"]["qty"] for a in starts)
            self.assertLessEqual(started, demand, row["note"])
            started_any = started_any or started > 0
            self.assertTrue(all(action["ok"] for action in row["actions"]))
        self.assertTrue(started_any)

    def test_each_rule_gives_the_same_result_twice_for_one_seed(self):
        for name in POLICIES:
            with self.subTest(rule=name):
                _, first, first_rows = self.run_rule(name, run="a")
                _, second, second_rows = self.run_rule(name, run="b")

                self.assertEqual(first, second)
                for row in first_rows + second_rows:
                    del row["created_at"]
                self.assertEqual(first_rows, second_rows)


if __name__ == "__main__":
    unittest.main()
