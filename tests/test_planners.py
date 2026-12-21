"""Tests for the planners: `first_come` running the small plant, its stock jobs and repairs on
hand-built states, and that planning is pure."""

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from digital_factory.decision_log import DecisionLog
from digital_factory.evaluation.runner import run_planner
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.plant.interface import JobView, MachineView, OrderView, Snapshot
from digital_factory.policies.base import PlannerSettings
from digital_factory.policies.planners import PLANNERS

ROOT = Path(__file__).resolve().parents[1]
SMALL = load(ROOT / "configs" / "small.toml")  # F001, F002 in G1 (M01, M02); F003, F004 in G2
FIRST_COME = PLANNERS["first_come"]
SETTINGS = PlannerSettings({"F002": 6, "F004": 6})


def machine(name, group, health=100.0, broken=False):
    return MachineView(
        name=name, group=group, rate=13, health=health, broken=broken, last_family=None, queue=()
    )


def job(id, machine, sku, state, finish, qty=8):
    return JobView(
        id=id,
        machine=machine,
        sku=sku,
        family=sku[:4],
        qty=qty,
        orders=(),
        state=state,
        due_at=None,
        expected_finish=finish,
    )


def snapshot(cash=10_000.0, stock=None, orders=(), jobs=(), machines=None):
    return Snapshot(
        tick=0,
        cash=cash,
        stock=stock or {},
        orders=orders,
        jobs=jobs,
        machines=machines
        or (machine("M01", "G1"), machine("M02", "G1"), machine("M03", "G2"), machine("M04", "G2")),
        last_tick={},
    )


def queued(plan):
    """The plan's new jobs: SKU -> (machine, qty, orders, has a position)."""
    return {
        a.args["sku"]: (a.args["machine"], a.args["qty"], a.args["orders"], "position" in a.args)
        for a in plan.actions
        if a.kind == "queue_job"
    }


def repaired(plan):
    return [a.args["machine"] for a in plan.actions if a.kind == "repair_machine"]


class TestFirstComeRunsThePlant(unittest.TestCase):
    def test_50_ticks_of_the_small_plant_ship_orders_and_no_action_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "plant.db")
            plant = EmulatedPlant(SMALL, seed=0, history=History(path))
            decisions = DecisionLog(path)

            run_planner(plant, FIRST_COME, 50, decisions)

            rows = decisions.read()
            with closing(sqlite3.connect(path)) as conn:
                sql = "SELECT COUNT(*) FROM orders WHERE status = 'shipped' AND job IS NOT NULL"
                shipped_from_jobs = conn.execute(sql).fetchone()[0]
        self.assertEqual(plant.snapshot().tick, 50)
        self.assertGreater(shipped_from_jobs, 50)
        self.assertEqual([row["tick"] for row in rows], list(range(50)))
        self.assertEqual(
            {(row["who"], row["mode"]) for row in rows}, {("planner:first_come", "planner")}
        )
        self.assertEqual(rows[0]["settings"], {"stock_cover": {"F002": 6, "F004": 6}})
        self.assertTrue(rows[0]["note"].startswith("Queued "))
        actions = [action for row in rows for action in row["actions"]]
        self.assertGreater(len(actions), 50)
        self.assertEqual([a["message"] for a in actions if not a["ok"]], [])  # none refused
        kinds = {a["kind"] for a in actions}
        self.assertEqual(kinds, {"queue_job", "repair_machine"})


class TestStockJobs(unittest.TestCase):
    def test_a_stock_sku_below_its_cover_gets_a_job_for_the_shortfall_and_one_at_it_none(self):
        # 10 units of F002 and of F004 expected a tick; their first SKUs take 0.8 of them, so
        # 6 ticks of cover is 48 units. F002-001 has 40 in stock and 8 in a job: at its cover.
        # F004-001 has 30 in stock: 18 short. F002-002 takes 0.05: 3 units, none in stock.
        state = snapshot(
            stock={"F002-001": 40, "F004-001": 30},
            jobs=(job("J1", "M01", "F002-001", "running", finish=0, qty=8),),
        )
        forecast = {t: {"F001": 5.0, "F002": 10.0, "F003": 5.0, "F004": 10.0} for t in (1, 2)}

        jobs = queued(FIRST_COME.plan(state, forecast, SETTINGS, SMALL))

        self.assertNotIn("F002-001", jobs)
        self.assertEqual(jobs["F004-001"], ("M03", 18, [], False))  # first in config order
        self.assertEqual(jobs["F002-002"], ("M02", 3, [], False))  # M01 has a tick of work
        self.assertEqual(len(jobs), 9)  # every other stock SKU is short of its 3 units
        self.assertFalse({sku for sku in jobs if sku.startswith(("F001", "F003"))})


class TestRepairs(unittest.TestCase):
    def test_a_broken_machine_is_repaired_when_cash_allows(self):
        # M01 runs a job for 4 ticks and M02 is broken; M03 is worn and idle, M04 worn and
        # running. An order of F001 waits for a job. Repairs cost $300 each.
        machines = (
            machine("M01", "G1"),
            machine("M02", "G1", broken=True),
            machine("M03", "G2", health=50.0),
            machine("M04", "G2", health=50.0),
        )
        jobs = (
            job("J1", "M01", "F001-002", "running", finish=3),
            job("J2", "M04", "F003-001", "running", finish=1),
        )
        order = OrderView(
            id="O0-1",
            sku="F001-001",
            family="F001",
            kind="order",
            qty=10,
            placed_at=0,
            due_at=20,
            price=90.0,
            rush=False,
            job=None,
            expected_finish=None,
        )

        def plan(cash):
            state = snapshot(cash=cash, orders=(order,), jobs=jobs, machines=machines)
            return FIRST_COME.plan(state, {}, SETTINGS, SMALL)

        rich, short, poor = plan(1000.0), plan(400.0), plan(100.0)

        self.assertEqual(repaired(rich), ["M02", "M03"])  # broken first; M04 is running
        self.assertEqual(rich.note, "Queued 1 job for 1 order (10 units); repaired M02 and M03.")
        self.assertEqual(queued(rich)["F001-001"], ("M02", 10, ["O0-1"], False))
        self.assertEqual(repaired(short), ["M02"])  # $100 left after it
        self.assertEqual(repaired(poor), [])
        self.assertEqual(queued(poor)["F001-001"][0], "M01")  # not on the machine left broken


class TestPurity(unittest.TestCase):
    def test_the_same_snapshot_gives_the_same_plan_and_planning_changes_nothing(self):
        plant = EmulatedPlant(SMALL, seed=3)
        run_planner(plant, FIRST_COME, 5)
        state, forecast = plant.snapshot(), plant.forecast()

        first = FIRST_COME.plan(state, forecast, SETTINGS, SMALL)
        second = FIRST_COME.plan(state, forecast, SETTINGS, SMALL)

        self.assertEqual(first, second)
        self.assertGreater(len(first.actions), 0)
        self.assertEqual(plant.snapshot(), state)
        self.assertEqual(plant.forecast(), forecast)


if __name__ == "__main__":
    unittest.main()
