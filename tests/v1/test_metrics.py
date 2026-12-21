"""Tests for the operational metrics, on a small hand-built history."""

import os
import tempfile
import unittest

from digital_factory.v1.decision_log import DecisionLog, DecisionRecord, action_entry
from digital_factory.v1.evaluation.metrics import compute
from digital_factory.v1.plant.history import History
from digital_factory.v1.plant.interface import Action, ActionResult, MachineView, Snapshot


def snapshot(tick, cash, stock, in_production, **sales):
    """The plant's state at the end of `tick`, with what the tick sold and cost."""
    machine = MachineView("line", 100.0, in_production, 30, False, "unit")
    last_tick = {
        "tick": tick,
        "price": 150.0,
        "running_cost": 300.0,
        "holding_cost": 2.0 * stock,
        "repairs": 0,
        "repair_cost": 0.0,
        **sales,
    }
    return Snapshot(tick, "DAY", cash, {"unit": stock}, (machine,), (), last_tick)


def refused_start(tick):
    """A rule's decision at `tick` with one action the plant refused."""
    entry = action_entry(Action("start_job", {"qty": 40}), ActionResult(False, "No room."), True)
    return DecisionRecord(
        "rule:test", "closed-loop", snapshot(tick, 0.0, 0, 0), "", actions=[entry]
    )


class TestMetrics(unittest.TestCase):
    def test_metrics_of_a_hand_built_history(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "plant.db")
        history, decisions = History(path), DecisionLog(path)
        history.log_run_info({"starting_cash": 5000.0, "capacity": 30})
        # Tick 0: start 10 units ($500 of materials); a start of 40 units is refused.
        decisions.record(refused_start(0))
        # Tick 1: nothing sells. Cash 5000 - 500 - 300 = 4200.
        history.log_state(
            snapshot(1, 4200.0, 0, 10, demand=4, units_sold=0, units_finished=0, revenue=0.0)
        )
        # A repair ($200). Tick 2: the 10 units finish, 6 of them sell at $150 and 4 stay in
        # stock ($8 of storage). Cash 4200 - 200 + 900 - 300 - 8 = 4592.
        history.log_state(
            snapshot(
                2,
                4592.0,
                4,
                0,
                demand=6,
                units_sold=6,
                units_finished=10,
                revenue=900.0,
                repairs=1,
                repair_cost=200.0,
            )
        )
        # Start 6 units ($300). Tick 3: the 4 in stock sell at $140. Cash 4592 - 300 + 560 - 300.
        history.log_state(
            snapshot(3, 4552.0, 0, 6, demand=5, units_sold=4, units_finished=0, revenue=560.0)
        )
        # Left by an earlier, longer run on the same file: tick 4, and a refusal at tick 3.
        history.log_state(
            snapshot(4, 9999.0, 0, 30, demand=9, units_sold=9, units_finished=9, revenue=1.0)
        )
        decisions.record(refused_start(3))

        metrics = compute(path, until_tick=3)

        self.assertEqual(metrics.ticks, 3)
        self.assertEqual(metrics.profit, 4552.0 - 5000.0)  # -448
        self.assertEqual((metrics.unsold_stock, metrics.units_in_production), (0, 6))
        self.assertEqual(metrics.revenue, 900.0 + 560.0)
        self.assertEqual(metrics.running_cost, 3 * 300.0)
        self.assertEqual(metrics.storage_cost, 4 * 2.0)
        self.assertEqual((metrics.repairs, metrics.repair_cost), (1, 200.0))
        # 0 + 6 + 4 = 10 units sold of 4 + 6 + 5 = 15 demanded.
        self.assertAlmostEqual(metrics.met_demand_pct, 10 / 15 * 100)
        self.assertEqual(metrics.lost_demand, 15 - 10)
        # Units on the line (in production at the end, plus finished) over 3 ticks of 30:
        # (10 + 0) + (0 + 10) + (6 + 0) = 26 of 90.
        self.assertAlmostEqual(metrics.line_utilization_pct, 26 / 90 * 100)
        self.assertAlmostEqual(metrics.throughput, 10 / 3)
        self.assertAlmostEqual(metrics.average_stock, (0 + 4 + 0) / 3)
        self.assertEqual(metrics.refused_actions, 1)  # the refusal at tick 3 came later
        # The whole file counts the earlier run's tick and refusal too.
        self.assertEqual((compute(path).ticks, compute(path).refused_actions), (4, 2))

        # Before the first tick there is nothing to divide by.
        empty = compute(path, until_tick=0)
        self.assertEqual((empty.ticks, empty.profit, empty.refused_actions), (0, 0.0, 0))
        self.assertIsNone(empty.met_demand_pct)
        self.assertIsNone(empty.line_utilization_pct)
        self.assertIsNone(empty.throughput)


if __name__ == "__main__":
    unittest.main()
