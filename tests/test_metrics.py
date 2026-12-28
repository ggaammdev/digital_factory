"""Tests for the operational metrics: a hand-calculated run of a tiny plant, cut at a tick, and
the time `compute` takes on 50 ticks of the large plant."""

import os
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from digital_factory.decision_log import DecisionLog, DecisionRecord, action_entry
from digital_factory.evaluation.metrics import compute
from digital_factory.evaluation.runner import run_planner
from digital_factory.plant.config import BreakdownConfig, load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.plant.interface import Action, ActionResult
from digital_factory.plant.orders import csv_text
from digital_factory.policies.registry import make_planner
from tests.test_plant import LAST_ROW, tiny_config, with_family, with_machine

ROOT = Path(__file__).resolve().parents[1]

# The tiny plant of `tests/test_plant.py` (machines of rate 5, running $10 a tick), with:
# F001 (G1, made to order: $10 a unit, $30) late by 10% a tick and cancelled 2 ticks late;
# F003 like it but in G2, beside the stock family F002 ($5 a unit, $10, held at $0.50);
# M01 worn out by one tick's work (it then breaks down for sure); M03 a tick to change over.
ROWS = [
    (0, "F001-001", 5, 1, 30),  # O0-1: made on M01 at tick 0, on time
    (0, "F001-002", 5, 1, 30),  # O0-2: made on M02 at tick 2, a tick late
    (0, "F001-001", 3, 1, 30),  # O0-3: never queued, cancelled at tick 3
    (0, "F002-001", 4, 0, 10),  # O0-4: stock order, no stock: lost
    (0, "F003-001", 5, 3, 30),  # O0-5: made on M03 at tick 2 after a changeover, on time
    (2, "F002-001", 4, 0, 10),  # O2-1: stock order, filled from the 5 made at tick 0
    (3, "F001-001", 2, 5, 30),  # O3-1: open at the end
    (4, "F001-002", 1, 2, 30),  # O4-1: arrives after the last tick, left out
    LAST_ROW,
]


def tiny_plant(folder):
    orders = Path(folder) / "orders.csv"
    orders.write_text(csv_text([]) + "\n".join(",".join(map(str, row)) for row in ROWS) + "\n")
    config = with_family(tiny_config(orders), "F001", late_penalty=0.1, cancel_after=2)
    f003 = replace(config.family("F001"), name="F003", group="G2", skus=1)
    config = replace(config, families=(*config.families, f003))
    config = with_machine(config, "M01", wear_per_unit=20.0, breakdown=BreakdownConfig(100, 1.0))
    config = with_machine(config, "M03", changeover_ticks=1)
    path = os.path.join(folder, "plant.db")
    return EmulatedPlant(config, seed=0, history=History(path)), DecisionLog(path), path


def act(plant, kind, **args):
    action = Action(kind, args)
    return action_entry(action, plant.apply(action), plant.applies_actions)


class TestHandCalculatedRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        plant, decisions, cls.path = tiny_plant(folder.name)

        def record(who, mode, actions):
            decisions.record(DecisionRecord(who, mode, plant.clock, {}, actions=actions))

        record("planner:test", "planner", [
            act(plant, "queue_job", machine="M01", sku="F001-001", qty=5, orders=["O0-1"]),
            act(plant, "queue_job", machine="M03", sku="F002-001", qty=5, orders=[]),
            act(plant, "queue_job", machine="M03", sku="F003-001", qty=5, orders=["O0-5"]),
        ])  # fmt: skip
        plant.tick()  # 0: J1 and J2 made ($50 + $25), O0-1 ships ($150); 5 in stock ($2.50)
        plant.tick()  # 1: M01 breaks down; M03 changes over to J3 ($50); 5 in stock ($2.50)
        record("planner:test", "planner", [
            act(plant, "queue_job", machine="M02", sku="F001-002", qty=5, orders=["O0-2"]),
        ])  # fmt: skip
        record("agent:test", "closed-loop", [
            act(plant, "repair_machine", machine="M01"),  # $100
            act(plant, "hold_job", job="J4"),
            act(plant, "release_job", job="J4"),
            act(plant, "move_job", job="J99", machine="M02", position=0),  # refused
            # The operator's own: no change to the schedule, so not among `claude_changes`.
            action_entry(Action("start_autopilot", {"ticks": 5}), ActionResult(True, ""), True),
        ])  # fmt: skip
        plant.tick()  # 2: O2-1 ($40), O0-2 ($150 less $15) and O0-5 ($150) ship; J4 $50
        plant.tick()  # 3: O0-3 cancelled; 1 in stock ($0.50) at ticks 2 and 3
        cls.cash = plant.last_tick["cash"]  # before the next tick's arrivals
        cls.metrics = compute(cls.path)

    def test_money_orders_and_deliveries_match_the_hand_calculation(self):
        m = self.metrics
        self.assertEqual((m.ticks, m.starting_cash, m.final_cash), (4, 1000.0, 1154.0))
        money = (m.revenue, m.penalties, m.materials_cost, m.running_cost, m.holding_cost,
                 m.repair_cost)  # fmt: skip
        self.assertEqual(money, (490.0, 15.0, 175.0, 40.0, 6.0, 100.0))
        self.assertEqual(m.profit, 154.0)
        self.assertEqual(m.profit, round(m.final_cash - m.starting_cash, 2))
        self.assertEqual(m.final_cash, self.cash)
        orders = (m.orders_placed, m.orders_shipped, m.orders_shipped_late, m.orders_lost,
                  m.orders_cancelled, m.orders_open)  # fmt: skip
        self.assertEqual(orders, (7, 4, 1, 1, 1, 1))
        self.assertEqual(m.on_time_delivery_pct, 50.0)  # O0-1 and O0-5 of the 4 due by tick 3
        self.assertEqual(m.mean_lateness_ticks, 1.0)
        self.assertEqual(m.fill_rate_pct, 50.0)  # 4 of 8 units
        self.assertEqual(m.average_stock, 3.0)  # (5 + 5 + 1 + 1) / 4

    def test_machines_decisions_and_groups_match_the_hand_calculation(self):
        m = self.metrics
        self.assertEqual(m.units_made, 20)
        self.assertAlmostEqual(m.utilization_pct, 100 / 3)  # 20 of 4 ticks × 3 machines × 5
        work = (m.changeover_ticks, m.downtime_ticks, m.breakdowns, m.repairs)
        self.assertEqual(work, (1.0, 1, 1, 1))
        self.assertEqual(m.machines["M01"].utilization_pct, 25.0)
        self.assertEqual(m.machines["M03"].changeover_ticks, 1.0)
        self.assertEqual(m.refused_actions, 1)
        self.assertEqual(m.claude_changes, {"move_job": 0, "hold_job": 1, "release_job": 1,
                                            "repair_machine": 1, "set_stock_cover": 0})  # fmt: skip

        g1, g2 = m.groups["G1"], m.groups["G2"]
        self.assertEqual(list(m.groups), ["G1", "G2"])
        # A group's profit leaves out the running cost: 300 - 15 - 100 - 100; 190 - 75 - 6.
        self.assertEqual((g1.revenue, g1.materials_cost, g1.repair_cost, g1.profit),
                         (300.0, 100.0, 100.0, 85.0))  # fmt: skip
        self.assertEqual((g2.revenue, g2.holding_cost, g2.profit), (190.0, 6.0, 109.0))
        self.assertEqual((g1.orders_placed, g1.orders_cancelled, g1.orders_open), (4, 1, 1))
        self.assertAlmostEqual(g1.on_time_delivery_pct, 100 / 3)
        self.assertIsNone(g1.fill_rate_pct)  # no stock orders: nothing to divide by
        self.assertEqual((g2.on_time_delivery_pct, g2.fill_rate_pct), (100.0, 50.0))
        self.assertIsNone(g2.mean_lateness_ticks)
        self.assertEqual((g1.utilization_pct, g2.utilization_pct), (25.0, 50.0))
        self.assertEqual((g1.downtime_ticks, g2.changeover_ticks), (1, 1.0))
        self.assertEqual((g1.average_stock, g2.average_stock), (0.0, 3.0))
        self.assertEqual(m.as_dict()["groups"]["G2"]["profit"], 109.0)

    def test_until_tick_cuts_every_measure_at_that_tick(self):
        m = compute(self.path, until_tick=1)
        self.assertEqual((m.ticks, m.final_cash, m.profit), (2, 1000.0, 0.0))
        self.assertEqual((m.revenue, m.materials_cost, m.holding_cost), (150.0, 75.0 + 50.0, 5.0))
        orders = (m.orders_placed, m.orders_shipped, m.orders_lost, m.orders_cancelled,
                  m.orders_open)  # fmt: skip
        self.assertEqual(orders, (5, 1, 1, 0, 3))
        self.assertAlmostEqual(m.on_time_delivery_pct, 100 / 3)  # O0-1 of O0-1 to O0-3
        self.assertIsNone(m.mean_lateness_ticks)
        self.assertEqual(m.fill_rate_pct, 0.0)
        self.assertEqual((m.downtime_ticks, m.repairs, m.refused_actions), (1, 0, 0))
        self.assertEqual(sum(m.claude_changes.values()), 0)


class TestLargePlant(unittest.TestCase):
    def test_compute_on_50_ticks_of_the_large_plant_takes_under_2_seconds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "plant.db")
            config = load(ROOT / "configs" / "large.toml")
            plant = EmulatedPlant(config, seed=0, history=History(path))
            run_planner(plant, make_planner("earliest_due", config), 50, DecisionLog(path))
            start = time.perf_counter()
            metrics = compute(path)
            elapsed = time.perf_counter() - start
            with closing(sqlite3.connect(path)) as conn:
                placed = conn.execute("SELECT SUM(orders_placed) FROM ticks").fetchone()[0]
        self.assertLess(elapsed, 2)
        self.assertEqual((metrics.ticks, len(metrics.groups), len(metrics.machines)), (50, 5, 20))
        # The cash at the last tick's end, before the next tick's orders shipped from stock.
        cash = plant.last_tick["cash"]
        self.assertEqual(metrics.profit, round(cash - plant.config.starting_cash, 2))
        self.assertEqual(metrics.final_cash, cash)
        self.assertEqual(metrics.orders_placed, placed)
        self.assertEqual(sum(metrics.claude_changes.values()), 0)  # a planner alone


if __name__ == "__main__":
    unittest.main()
