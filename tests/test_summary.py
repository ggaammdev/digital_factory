"""Tests for the bounded summary of a plant's state: its counts on a hand-built state, and its
size and speed on the large plant, since nothing sent to Claude may grow with the catalog."""

import json
import re
import time
import unittest
from pathlib import Path

from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.interface import JobView, MachineView, OrderView, Snapshot
from digital_factory.plant.summary import summarize
from tests.test_history import queue_new_orders

ROOT = Path(__file__).resolve().parents[1]


def order(id, sku, due_at, job=None, finish=None, rush=False):
    return OrderView(
        id=id,
        sku=sku,
        family=sku[:4],
        kind="order",
        qty=10,
        placed_at=0,
        due_at=due_at,
        price=80.0,
        rush=rush,
        job=job,
        expected_finish=finish,
    )


def job(id, machine, sku, state, finish):
    return JobView(
        id=id,
        machine=machine,
        sku=sku,
        family=sku[:4],
        qty=10,
        orders=(),
        state=state,
        due_at=None,
        expected_finish=finish,
    )


def machine(name, group, broken=False):
    return MachineView(
        name=name, group=group, rate=13, health=80.0, broken=broken, last_family=None, queue=()
    )


class TestSummary(unittest.TestCase):
    def test_a_hand_built_state_of_the_small_plant(self):
        # Tick 5. F001 and F002 are G1's families, F003 and F004 G2's.
        snapshot = Snapshot(
            tick=5,
            cash=1234.567,
            stock={"F002-001": 4, "F002-003": 3, "F004-002": 5},
            orders=(
                order("O1-1", "F001-001", due_at=4, job="J1", finish=5),  # late
                order("O2-1", "F001-002", due_at=6, job="J2", finish=7),  # at risk
                order("O3-1", "F003-001", due_at=9, job="J3", finish=None),  # in a held job
                order("O4-1", "F003-004", due_at=12, rush=True),  # unassigned
            ),
            jobs=(
                job("J1", "M01", "F001-001", "running", 5),
                job("J2", "M01", "F001-002", "queued", 7),
                job("J3", "M03", "F003-001", "held", None),
                job("J4", "M04", "F004-002", "queued", 6),
            ),
            machines=(
                machine("M01", "G1"),
                machine("M02", "G1"),
                machine("M03", "G2"),
                machine("M04", "G2", broken=True),
            ),  # fmt: skip
            last_tick={},
        )
        forecast = {6: {"F001": 10.04, "F002": 3.0}, 7: {"F001": 10.04, "F004": 2.5}}

        summary = summarize(snapshot, forecast, load(ROOT / "configs" / "small.toml"))

        self.assertEqual(
            summary["totals"],
            {"tick": 5, "cash": 1234.57, "open_orders": 4, "unassigned_orders": 1,
             "at_risk_orders": 1, "late_orders": 1, "rush_orders": 1, "jobs_queued": 2,
             "jobs_held": 1, "machines_broken": 1, "units_in_stock": 12},
        )  # fmt: skip
        # G1: M01's last job finishes in tick 7, 3 ticks of work, and M02 has none.
        # G2: M04's job finishes in tick 6, 2 ticks of work; M03's job is held.
        self.assertEqual(
            summary["groups"],
            {"G1": {"machines": 2, "machines_broken": 0, "queued_work_ticks": 1.5,
                    "open_orders": 2, "late_orders": 1},
             "G2": {"machines": 2, "machines_broken": 1, "queued_work_ticks": 1.0,
                    "open_orders": 2, "late_orders": 0}},
        )  # fmt: skip
        families = summary["families"]
        self.assertEqual(list(families), ["F001", "F002", "F003", "F004"])
        self.assertEqual(
            families["F001"],
            {"kind": "order", "units_in_stock": 0, "open_orders": 2, "late_orders": 1,
             "expected_units": 20.1},
        )  # fmt: skip
        self.assertEqual(
            [(f["kind"], f["units_in_stock"], f["expected_units"]) for f in families.values()],
            [("order", 0, 20.1), ("stock", 7, 3.0), ("order", 0, 0.0), ("stock", 5, 2.5)],
        )

    def test_the_large_plant_after_10_ticks_is_summed_up_in_under_20000_characters(self):
        config = load(ROOT / "configs" / "large.toml")
        plant = EmulatedPlant(config, seed=0)
        for _ in range(10):
            queue_new_orders(plant)
            plant.tick()
        queue_new_orders(plant)
        snapshot, forecast = plant.snapshot(), plant.forecast()

        start = time.perf_counter()
        summary = summarize(snapshot, forecast, config)
        elapsed = time.perf_counter() - start

        text = json.dumps(summary)
        self.assertLess(len(text), 20_000)
        self.assertLess(elapsed, 0.2)
        self.assertIsNone(re.search(r"F\d{3}-\d{3}", text))  # no SKU named
        self.assertEqual((len(summary["groups"]), len(summary["families"])), (5, 100))
        totals = summary["totals"]
        self.assertEqual((totals["tick"], totals["open_orders"]), (10, len(snapshot.orders)))
        self.assertGreater(totals["jobs_queued"], 0)


if __name__ == "__main__":
    unittest.main()
