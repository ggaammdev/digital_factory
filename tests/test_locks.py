"""Tests for locks: a job a person placed keeps its place while the planners schedule the rest
around it, and what it uses isn't given away. Small states made by hand, on the tiny plant of
`tests.test_plant` (5 units a tick, a tick to change over) or on the small one."""

import unittest
from dataclasses import replace

from digital_factory.decision_log import DecisionLog
from digital_factory.policies.base import PlannerSettings, planner_tick
from digital_factory.policies.locks import Lock, add_lock, drop, refresh, reserved_cash
from digital_factory.policies.planners import PLANNERS
from tests.test_planners import (
    SETTINGS,
    SMALL,
    job,
    machine,
    one_machine_for_two_families,
    queued,
    repaired,
    snapshot,
)
from tests.test_plant import PlantTest


class LockTest(PlantTest):
    """A tiny plant whose only machine of G1, M01, makes the families F001 and F003, and the
    locks a person set on it."""

    def start(self, rows):
        self.tiny, self.locks = self.plant(rows, 5000.0, one_machine_for_two_families), ()

    def move(self, job, position):
        """A person moves a job, which locks it."""
        self.assertTrue(
            self.act(self.tiny, "move_job", job=job, machine="M01", position=position).ok
        )
        self.locks = add_lock(self.locks, self.tiny.snapshot(), job)

    def change(self, kind, job):
        """A person holds or releases a job."""
        before = self.tiny.snapshot()
        self.assertTrue(self.act(self.tiny, kind, job=job).ok)
        self.locks = refresh(self.locks, before, self.tiny.snapshot())

    def plan(self, planner="family_batch", decisions=None):
        """The planner plans around the locks, and the plant carries the plan out."""
        settings = replace(PlannerSettings.default(self.tiny.config), locks=self.locks)
        return planner_tick(self.tiny, PLANNERS[planner], settings, decisions)

    def tick(self):
        before = self.tiny.snapshot()
        self.tiny.tick()
        self.locks = refresh(self.locks, before, self.tiny.snapshot())

    def queue_now(self):
        return self.tiny.snapshot().machines[0].queue

    def ahead(self):
        """Each locked job's `ahead`."""
        return {lock.job: lock.ahead for lock in self.locks}


class TestKeepingTheirPlace(LockTest):
    # J1 and J2 (F003, 4 ticks each) wait on M01 before J3 (F001, a tick). Each later tick
    # brings an order of F003 that is due soon: `family_batch` queues its job right after J2.
    rows = [(0, "F003-001", 20, 10, 30), (0, "F003-002", 20, 12, 30), (0, "F001-001", 5, 30, 30)]
    rows += [(tick, "F003-001", 5, 6, 30) for tick in range(1, 10)]

    def ten_ticks(self, decisions=None):
        """`ahead` of J3's lock after each of 10 ticks of `family_batch`."""
        ahead = []
        for _ in range(10):
            self.plan(decisions=decisions)
            self.tick()
            ahead.append(self.ahead().get("J3"))
        return ahead

    def test_a_locked_job_keeps_its_place_through_10_ticks_and_is_made(self):
        self.start(self.rows)
        for number, sku in enumerate(("F003-001", "F003-002", "F001-001"), 1):
            self.queue(self.tiny, "M01", sku, 20 if number < 3 else 5, [f"O0-{number}"])
        unlocked = self.tiny.clone()
        self.move("J3", 9)  # past the end: the place it gets counts
        self.assertEqual(self.locks, (Lock("J3", "M01", 2),))
        decisions = DecisionLog(str(self.folder / "plant.db"))

        # J1 starts in tick 0 and J2 in tick 4. J3 changes M01 over in tick 8 and is made in 9.
        self.assertEqual(self.ten_ticks(decisions), [1] * 4 + [0] * 5 + [None])
        self.assertEqual(self.tiny.last_tick["jobs_finished"], 1)
        self.assertNotIn("J3", self.queue_now())
        stored = [row["settings"]["locks"] for row in decisions.read()]
        self.assertEqual(stored[0], [{"job": "J3", "machine": "M01", "ahead": 2}])

        self.tiny, self.locks = unlocked, ()
        self.ten_ticks()
        self.assertEqual(self.queue_now()[-1], "J3")  # without its lock it still waits, last


class TestSeveralLocks(LockTest):
    def setUp(self):
        """J1 to J4 wait on M01, a tick each; two urgent orders arrive at ticks 0 and 1."""
        super().setUp()
        rows = [(0, "F001-001", 5, 20 + n, 30) for n in range(4)]
        self.start([*rows, (0, "F001-002", 5, 2, 30), (1, "F001-002", 5, 2, 30)])
        for number in range(1, 5):
            self.queue(self.tiny, "M01", "F001-001", 5, [f"O0-{number}"])

    def test_the_newest_lock_gets_its_place_and_the_older_ones_behind_it_move_back(self):
        self.move("J3", 0)
        self.move("J4", 0)
        self.assertEqual(self.ahead(), {"J3": 1, "J4": 0})
        self.move("J2", 1)
        self.assertEqual(self.ahead(), {"J3": 2, "J4": 0, "J2": 1})
        self.move("J4", 1)  # a job locked before: its new lock replaces the old one
        self.assertEqual(self.queue_now(), ("J2", "J4", "J3", "J1"))
        self.assertEqual(self.ahead(), {"J3": 2, "J2": 0, "J4": 1})

        self.plan("earliest_due")  # J5, for the urgent order, goes behind all three
        self.assertEqual(self.queue_now(), ("J2", "J4", "J3", "J5", "J1"))
        self.assertEqual(drop(self.locks, "J2"), self.locks[:1] + self.locks[2:])

    def test_a_lock_outlasts_a_hold_and_two_locks_never_ask_for_the_same_place(self):
        self.move("J1", 0)
        self.move("J2", 1)
        self.change("hold_job", "J1")
        self.plan("earliest_due")  # one job may still be made before J2, and J1 won't be
        self.assertEqual(self.queue_now(), ("J1", "J5", "J2", "J3", "J4"))
        self.tick()  # J5 is made
        self.assertEqual(self.ahead(), {"J1": 0, "J2": 0})

        self.change("release_job", "J1")
        self.assertEqual(self.ahead(), {"J1": 0, "J2": 1})
        self.plan("earliest_due")
        self.assertEqual(self.queue_now(), ("J1", "J2", "J6", "J3", "J4"))


class TestWhatALockedJobUses(LockTest):
    def test_a_held_job_is_left_alone_and_gets_no_second_job(self):
        # J1 is for the only order of F001; J2 covers F002-001's target, 2 ticks of 5 units.
        self.start(
            [(0, "F001-001", 5, 3, 30), *((tick, "F002-001", 5, 0, 10) for tick in range(1, 9))]
        )
        self.queue(self.tiny, "M01", "F001-001", 5, ["O0-1"])
        self.queue(self.tiny, "M03", "F002-001", 10)
        self.move("J1", 0)
        self.change("hold_job", "J1")
        self.change("hold_job", "J2")

        for _ in range(3):
            self.assertEqual(self.plan().actions, ())
            self.tick()
        self.assertEqual([j.state for j in self.tiny.snapshot().jobs], ["held", "held"])
        self.assertEqual(self.locks, (Lock("J1", "M01", 0),))

    def test_a_new_job_goes_to_another_machine_when_a_long_locked_job_fills_the_first(self):
        self.start([(0, "F001-001", 5, 3, 30)])
        order = replace(self.tiny.snapshot().orders[0], due_at=20)
        long = replace(job("J1", "M01", "F001-002", "queued", finish=12, qty=156), due_at=20)
        settings = replace(SETTINGS, locks=(Lock("J1", "M01", 0),))
        for planner in PLANNERS.values():
            for jobs, chosen in (((long,), "M02"), ((), "M01")):
                plan = planner.plan(snapshot(orders=(order,), jobs=jobs), {}, settings, SMALL)
                self.assertEqual(queued(plan)["F001-001"][0], chosen, planner.name)

    def test_no_job_for_stock_and_no_early_repair_is_planned_with_cash_set_aside(self):
        # M02 is broken and M03 worn: a repair costs $300. J1's materials are set aside.
        machines = (
            machine("M01", "G1"),
            machine("M02", "G1", broken=True),
            machine("M03", "G2", health=50.0),
            machine("M04", "G2"),
        )
        waiting = job("J1", "M01", "F001-001", "queued", finish=3, qty=40)
        locks = (Lock("J1", "M01", 0),)
        forecast = {1: {"F002": 10.0, "F004": 10.0}}
        state = snapshot(jobs=(waiting,), machines=machines)
        aside = reserved_cash(locks, state, SMALL)
        self.assertEqual(aside, round(40 * SMALL.family("F001").unit_cost, 2))
        running = replace(state, jobs=(replace(waiting, state="running"),))
        self.assertEqual(reserved_cash(locks, running, SMALL), 0)  # its materials are paid

        def plan(cash, locks=locks):
            settings = replace(SETTINGS, locks=locks)
            return PLANNERS["family_batch"].plan(
                replace(state, cash=cash), forecast, settings, SMALL
            )

        short = plan(aside + 300)  # the broken machine comes first
        self.assertEqual((repaired(short), queued(short)), (["M02"], {}))
        unlocked = plan(aside + 300, locks=())
        self.assertEqual((repaired(unlocked), len(queued(unlocked))), (["M02", "M03"], 10))
        rich = plan(aside + 600 + 100_000)
        self.assertEqual((repaired(rich), len(queued(rich))), (["M02", "M03"], 10))


if __name__ == "__main__":
    unittest.main()
