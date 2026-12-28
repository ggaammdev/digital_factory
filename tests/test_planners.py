"""Tests for the planners: `first_come` running the small plant, its stock jobs and repairs on
hand-built states, that planning is pure, and where `earliest_due` and `family_batch` put a new
job on a tiny plant, and on which machine."""

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from digital_factory.decision_log import DecisionLog
from digital_factory.evaluation.runner import run_planner
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.plant.interface import JobView, MachineView, OrderView, Snapshot
from digital_factory.policies.base import PlannerSettings, planner_tick
from digital_factory.policies.planners import (
    BATCH_SLACK,
    BATCH_WINDOW,
    MIN_STOCK_TARGET,
    PLANNERS,
    jobs_for_stock,
)
from tests.test_plant import PlantTest, with_machine

ROOT = Path(__file__).resolve().parents[1]
SMALL = load(ROOT / "configs" / "small.toml")  # F001, F002 in G1 (M01, M02); F003, F004 in G2
FIRST_COME = PLANNERS["first_come"]
SETTINGS = PlannerSettings({"F002": 6, "F004": 6})


def machine(name, group, health=100.0, broken=False):
    return MachineView(
        name=name, group=group, rate=12, health=health, broken=broken, last_family=None, queue=()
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
        cover = {"F002": 6, "F004": 6}
        self.assertEqual(rows[0]["settings"], {"stock_cover": cover, "locks": []})
        self.assertTrue(rows[0]["note"].startswith("Queued "))
        actions = [action for row in rows for action in row["actions"]]
        self.assertGreater(len(actions), 50)
        self.assertEqual([a["message"] for a in actions if not a["ok"]], [])  # none refused
        kinds = {a["kind"] for a in actions}
        self.assertEqual(kinds, {"queue_job", "repair_machine"})


class TestStockJobs(unittest.TestCase):
    def test_a_stock_sku_below_its_cover_gets_a_lot_or_its_shortfall_and_one_at_it_none(self):
        # 10 units of F002 and of F004 expected a tick; their first SKUs take 0.8 of them, so
        # 6 ticks of cover is 48 units. F002-001 has 40 in stock and 8 in a job: at its cover.
        # F004-001 has 30 in stock: 18 short, more than the largest order, 10. F002-002 takes
        # 0.05: 3 units, none in stock, so its job is made up to 10.
        state = snapshot(
            stock={"F002-001": 40, "F004-001": 30},
            jobs=(job("J1", "M01", "F002-001", "running", finish=0, qty=8),),
        )
        forecast = {t: {"F001": 5.0, "F002": 10.0, "F003": 5.0, "F004": 10.0} for t in (1, 2)}

        jobs = queued(FIRST_COME.plan(state, forecast, SETTINGS, SMALL))

        self.assertNotIn("F002-001", jobs)
        self.assertEqual(jobs["F004-001"], ("M03", 18, [], False))  # first in config order
        self.assertEqual(jobs["F002-002"], ("M02", 10, [], False))  # M01 has a tick of work
        self.assertEqual(len(jobs), 9)  # every other stock SKU is short of its 3 units
        self.assertFalse({sku for sku in jobs if sku.startswith(("F001", "F003"))})
        # Due when the stock runs out: F004-001's 30 units last 30 / 8 ticks; F002-002 has none.
        due = {job.sku: job.due_at for job in jobs_for_stock(state, forecast, SETTINGS, SMALL)}
        self.assertEqual((due["F004-001"], due["F002-002"]), (3, 0))

    def test_a_sku_whose_target_is_under_a_quarter_unit_gets_no_job_until_its_cover_is_raised(self):
        # 0.8 units of F002 expected a tick: 6 ticks of F002-002's 0.05 of them is 0.24 units,
        # and 12 ticks is 0.48. F002-001's 0.8 of them is 3.84 units.
        self.assertEqual(MIN_STOCK_TARGET, 0.25)
        forecast = {1: {"F002": 0.8}}

        def stock_jobs(cover):
            settings = PlannerSettings({"F002": cover})
            return {j.sku: j.qty for j in jobs_for_stock(snapshot(), forecast, settings, SMALL)}

        self.assertEqual(stock_jobs(6), {"F002-001": 10})
        self.assertEqual(stock_jobs(12), {f"F002-00{n}": 10 for n in range(1, 6)})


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
        run_planner(plant, FIRST_COME, 8)  # tick 8 brings orders and stock to make
        state, forecast = plant.snapshot(), plant.forecast()

        first = FIRST_COME.plan(state, forecast, SETTINGS, SMALL)
        second = FIRST_COME.plan(state, forecast, SETTINGS, SMALL)

        self.assertEqual(first, second)
        self.assertGreater(len(first.actions), 0)
        self.assertEqual(plant.snapshot(), state)
        self.assertEqual(plant.forecast(), forecast)


def two_families(config):
    """The tiny plant of `tests.test_plant` with a tick to change over on M01 and M02, and a
    second made-to-order family in G1, F003, like F001."""
    for name in ("M01", "M02"):
        config = with_machine(config, name, changeover_ticks=1)
    families = (*config.families, replace(config.family("F001"), name="F003"))
    return replace(config, families=families)


def one_machine_for_two_families(config):
    """The plant of `two_families` with group G1 down to M01."""
    config = two_families(config)
    return replace(config, machines=tuple(m for m in config.machines if m.name != "M02"))


class QueuePositionTest(PlantTest):
    def plan_on(self, planner, rows, jobs):
        """Queue `jobs` ((sku, order) pairs, 5 units each) on M01 of a tiny plant whose orders
        are `rows`, let the planner plan and apply its plan, and return the snapshot."""
        plant = self.plant(rows, adapt=one_machine_for_two_families)
        for sku, order in jobs:
            self.queue(plant, "M01", sku, 5, [order])
        planner_tick(plant, PLANNERS[planner], PlannerSettings.default(plant.config))
        return plant.snapshot()


class TestEarliestDue(QueuePositionTest):
    def test_a_rush_orders_job_goes_ahead_of_a_queued_job_due_later_and_not_with_first_come(self):
        # O0-1 is due at 20 and queued as J1. O0-2 is a rush order (above the $30 list
        # price), due at 3; the planner queues J2 for it on M01, the only machine of G1.
        rows = [(0, "F001-001", 5, 20, 30), (0, "F001-002", 5, 3, 45)]
        jobs = [("F001-001", "O0-1")]

        earliest = self.plan_on("earliest_due", rows, jobs)
        first = self.plan_on("first_come", rows, jobs)

        self.assertTrue(earliest.orders[1].rush)
        self.assertEqual(earliest.machines[0].queue, ("J2", "J1"))
        self.assertEqual([(j.id, j.expected_finish) for j in earliest.jobs], [("J2", 0), ("J1", 1)])
        self.assertEqual(first.machines[0].queue, ("J1", "J2"))


class TestFamilyBatch(QueuePositionTest):
    # J1 (F001, due at 18) and J2 (F003, due at 19) wait on M01; an order of F001 due at
    # `due` gets a new job, J3. Each job is 5 units, a tick of M01; a changeover is another.
    rows = [(0, "F001-001", 5, 18, 30), (0, "F003-001", 5, 19, 30)]
    jobs = [("F001-001", "O0-1"), ("F003-001", "O0-2")]

    def finishes(self, planner, due):
        snapshot = self.plan_on(planner, [*self.rows, (0, "F001-002", 5, due, 30)], self.jobs)
        return snapshot.machines[0].queue, {j.id: j.expected_finish for j in snapshot.jobs}

    def test_a_job_goes_after_a_queued_job_of_its_family_and_saves_a_changeover(self):
        queue, finish = self.finishes("family_batch", due=20)
        self.assertEqual(queue, ("J1", "J3", "J2"))
        self.assertEqual(finish, {"J1": 0, "J3": 1, "J2": 3})  # one changeover, before J2

        queue, finish = self.finishes("earliest_due", due=20)  # J1 and J2 are due sooner
        self.assertEqual(queue, ("J1", "J2", "J3"))
        self.assertEqual(finish, {"J1": 0, "J2": 2, "J3": 4})  # two changeovers

    def test_it_does_not_once_the_window_is_passed(self):
        self.assertEqual(BATCH_WINDOW, 12)
        queue, _ = self.finishes("family_batch", due=18 + BATCH_WINDOW)
        self.assertEqual(queue, ("J1", "J3", "J2"))
        queue, finish = self.finishes("family_batch", due=18 + BATCH_WINDOW + 1)
        self.assertEqual(queue, ("J1", "J2", "J3"))  # as earliest_due puts it
        self.assertEqual(finish["J3"], 4)


class TestFamilyBatchMachine(PlantTest):
    def machine_of_the_new_job(self, planner, plant):
        """Let the planner plan for the one unassigned order; the machine it queues J2 on."""
        planner_tick(plant, PLANNERS[planner], PlannerSettings.default(plant.config))
        return next(job.machine for job in plant.snapshot().jobs if job.id == "J2")

    def test_it_joins_a_job_of_its_family_on_a_machine_within_the_slack(self):
        # J1 (F001) waits on M02 with `ticks` ticks of work; M01 has none. An order of F001 due
        # 2 ticks after J1's needs a job.
        def choose(planner, ticks):
            plant = self.plant(
                [(0, "F001-001", 5, 18, 30), (0, "F001-002", 5, 20, 30)], adapt=two_families
            )
            self.queue(plant, "M02", "F001-001", 5 * ticks, ["O0-1"])
            return self.machine_of_the_new_job(planner, plant)

        self.assertEqual(BATCH_SLACK, 10)
        self.assertEqual(choose("family_batch", ticks=BATCH_SLACK), "M02")
        self.assertEqual(choose("family_batch", ticks=BATCH_SLACK + 1), "M01")
        self.assertEqual(choose("earliest_due", ticks=1), "M01")  # the least queued work

    def test_it_takes_an_idle_machine_that_made_its_family_last(self):
        def choose(planner):
            plant = self.plant(
                [(0, "F001-001", 5, 18, 30), (1, "F001-002", 5, 20, 30)], adapt=two_families
            )
            self.queue(plant, "M02", "F001-001", 5, ["O0-1"])
            plant.tick()  # M02 makes J1 and is idle; O1-1 arrives
            return self.machine_of_the_new_job(planner, plant)

        self.assertEqual(choose("family_batch"), "M02")
        self.assertEqual(choose("earliest_due"), "M01")  # first in config order


if __name__ == "__main__":
    unittest.main()
