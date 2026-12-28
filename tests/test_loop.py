"""Tests for the control loop and the registry of planners: the loop runs a plant as a planner
alone does, plans around a person's changes within the tick, and runs and stops the autopilot.
The hand-made states are on the tiny plant of `tests.test_plant` (5 units a tick)."""

from digital_factory.decision_log import DecisionLog
from digital_factory.evaluation.runner import run_planner
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.interface import Action
from digital_factory.policies.base import PlannerSettings, planner_tick
from digital_factory.policies.locks import Lock
from digital_factory.policies.loop import MAX_AUTOPILOT_TICKS, ControlLoop
from digital_factory.policies.registry import (
    DEFAULT_PLANNER,
    PLANNER_NAMES,
    RL_PLANNER,
    default_planner,
    make_planner,
)
from tests.test_planners import one_machine_for_two_families
from tests.test_plant import ROOT, PlantTest


class LoopTest(PlantTest):
    def loop(self, plant, decisions=None):
        """`family_batch` running `plant` with the config's settings."""
        planner = make_planner("family_batch", plant.config)
        return ControlLoop(plant, planner, PlannerSettings.default(plant.config), decisions)

    def log(self, name):
        return DecisionLog(str(self.folder / f"{name}.db"))

    def rows(self, decisions):
        """The rows of a decision log, without the time each was written."""
        return [{**row, "created_at": None} for row in decisions.read()]


class TestWithoutAPerson(LoopTest):
    def test_the_plant_goes_as_with_the_planner_alone_tick_for_tick(self):
        for name in ("small", "large"):
            with self.subTest(plant=name):
                config = load(ROOT / "configs" / f"{name}.toml")
                alone, expected = EmulatedPlant(config, seed=0), self.log(f"{name}-alone")
                planner = make_planner("family_batch", config)
                run_planner(alone, planner, 50, expected)
                planner_tick(alone, planner, PlannerSettings.default(config), expected)

                decisions = self.log(name)
                loop = self.loop(EmulatedPlant(config, seed=0), decisions)
                for _ in range(50):
                    loop.step()

                # Each tick's row: the state the planner saw, and its actions with their answers.
                self.assertEqual(self.rows(decisions), self.rows(expected))
                self.assertEqual(loop.plant.snapshot(), alone.snapshot())
                self.assertEqual([recent.tick for recent in loop.recent], list(range(50)))
                self.assertEqual(loop.recent[-1].totals, alone.last_tick)


class TestChanges(LoopTest):
    def setUp(self):
        """The planner has queued J1 to J3, a tick of work each, on M01, the only machine of G1."""
        super().setUp()
        rows = [(0, "F003-001", 5, 10, 30), (0, "F001-001", 5, 12, 30), (0, "F001-002", 5, 40, 30)]
        self.decisions = self.log("plant")
        self.control = self.loop(
            self.plant(rows, adapt=one_machine_for_two_families), self.decisions
        )

    def change(self, kind, **args):
        return self.control.change(Action(kind, args))

    def queue_now(self):
        return self.control.plant.snapshot().machines[0].queue

    def test_a_change_is_planned_around_in_the_tick_which_keeps_one_row(self):
        (planned,) = self.rows(self.decisions)
        self.assertEqual((self.queue_now(), len(planned["actions"])), (("J1", "J2", "J3"), 3))

        self.assertTrue(self.change("move_job", job="J3", machine="M01", position=0).ok)
        self.assertEqual(self.control.settings.locks, (Lock("J3", "M01", 0),))
        self.assertTrue(self.change("cancel_job", job="J1").ok)  # its order needs a new job

        self.assertEqual(self.queue_now(), ("J3", "J4", "J2"))  # J4 is due first, but J3 is locked
        (row,) = self.rows(self.decisions)
        self.assertEqual((row["tick"], row["state"]), (0, planned["state"]))
        self.assertEqual(row["actions"][:3], planned["actions"])
        self.assertIn("Job J4 queued on M01 at position 1", row["actions"][3]["message"])
        self.assertEqual(len(row["actions"]), len(self.control.plan.actions))
        self.assertEqual(row["settings"]["locks"], [{"job": "J3", "machine": "M01", "ahead": 0}])
        again = "Queued 1 job for 1 order (5 units)."
        self.assertEqual(row["note"], f"{planned['note']} After a change: {again}")

        self.control.step()  # J3 is made, which ends its lock
        self.assertEqual((self.queue_now(), self.control.settings.locks), (("J4", "J2"), ()))
        self.assertEqual([row["tick"] for row in self.rows(self.decisions)], [0, 1])
        self.assertEqual(self.control.recent[0].note, row["note"])

    def test_a_refused_change_changes_nothing(self):
        state, rows = self.control.plant.snapshot(), self.decisions.read()
        plan, settings = self.control.plan, self.control.settings
        refused = self.change("move_job", job="J3", machine="M03", position=0)
        self.assertFalse(refused.ok)
        self.assertIn("J3", refused.message)
        self.assertEqual((self.control.plant.snapshot(), self.decisions.read()), (state, rows))
        self.assertIs(self.control.plan, plan)
        self.assertIs(self.control.settings, settings)

    def test_a_stock_cover_and_a_dropped_lock_are_planned_with_at_once(self):
        self.control.set_cover("F002", 0)
        self.change("move_job", job="J3", machine="M01", position=0)
        self.control.drop_lock("J3")
        (row,) = self.rows(self.decisions)
        self.assertEqual(row["settings"], {"stock_cover": {"F002": 0}, "locks": []})
        with self.assertRaisesRegex(ValueError, "J3 isn't locked"):
            self.control.drop_lock("J3")
        for family in ("F009", "F001"):  # unknown, and made to order
            with self.assertRaisesRegex(ValueError, f"made to stock is named '{family}'"):
                self.control.set_cover(family, 4)
        with self.assertRaisesRegex(ValueError, "0 or more, not -1"):
            self.control.set_cover("F002", -1)

    def test_a_raised_cover_queues_its_stock_in_the_same_tick(self):
        loop = self.loop(EmulatedPlant(load(ROOT / "configs" / "small.toml"), seed=0))
        before = len(loop.plan.actions)
        loop.set_cover("F002", 40)
        added = loop.plan.actions[before:]
        self.assertEqual({action.args["sku"][:4] for action in added}, {"F002"})
        self.assertEqual(loop.plant.snapshot().tick, 0)


class TestFailure(LoopTest):
    def test_a_failure_halfway_leaves_the_loop_broken_and_a_refusal_does_not(self):
        def fail(*args):
            raise ValueError("the feed is down")

        loop = self.loop(EmulatedPlant(load(ROOT / "configs" / "small.toml"), seed=0))
        job = loop.plant.snapshot().jobs[-1].id
        refused = (
            lambda: loop.start(0),
            lambda: loop.set_cover("F009", 1),
            lambda: loop.drop_lock(job),
        )
        for refuse in refused:
            self.assertRaises(ValueError, refuse)
        self.assertFalse(loop.change(Action("release_job", {"job": job})).ok)
        self.assertIsNone(loop.broken)

        loop._plan = fail  # as any exception of the planner's
        with self.assertRaisesRegex(ValueError, "the feed is down"):
            loop.change(Action("hold_job", {"job": job}))

        self.assertIsInstance(loop.broken, ValueError)
        state, hold = loop.plant.snapshot(), Action("hold_job", {"job": job})
        for go_on in (loop.step, lambda: loop.change(hold), *refused):
            with self.assertRaisesRegex(RuntimeError, "failed halfway .* the feed is down"):
                go_on()
        self.assertEqual(loop.plant.snapshot(), state)


class TestAutopilot(LoopTest):
    def test_it_counts_down_and_a_pause_leaves_the_plant_where_it_was(self):
        loop = self.loop(self.plant([]))
        for ticks in (0, MAX_AUTOPILOT_TICKS + 1):
            with self.assertRaisesRegex(ValueError, "1 to 500 ticks"):
                loop.start(ticks)
        loop.start(3)
        loop.step()
        state = loop.plant.snapshot()
        self.assertEqual((loop.remaining, state.tick), (2, 1))
        loop.pause()
        self.assertEqual((loop.remaining, loop.stopped), (0, None))
        self.assertEqual(loop.plant.snapshot(), state)
        loop.start(1)
        loop.step()
        self.assertEqual((loop.remaining, loop.stopped), (0, None))  # it ran what was asked

    def test_it_stops_with_a_reason_where_the_orders_end(self):
        loop = self.loop(self.plant([]))  # the history ends at tick 40
        loop.start(MAX_AUTOPILOT_TICKS)
        while loop.remaining:
            loop.step()
        state = loop.plant.snapshot()
        self.assertEqual(state.tick, 40)
        self.assertIn("the order history ends at tick 40", loop.stopped)
        with self.assertRaisesRegex(ValueError, "ends at tick 40"):
            loop.step()
        self.assertEqual((loop.plant.snapshot(), len(loop.recent)), (state, 40))
        loop.start(5)
        self.assertEqual(loop.remaining, 0)
        self.assertIn("ends at tick 40", loop.stopped)

    def test_it_stops_when_the_plant_cannot_go_on(self):
        loop = self.loop(self.plant([], starting_cash=4))  # less than any unit's materials
        loop.start(5)
        self.assertEqual(loop.remaining, 0)
        self.assertIn("The plant can't go on: nothing is in stock", loop.stopped)
        loop.step()  # a person may still let its time pass
        self.assertEqual(loop.plant.snapshot().tick, 1)


class TestRegistry(PlantTest):
    def test_each_planner_is_found_by_its_name_and_another_name_is_refused(self):
        config = self.plant([]).config
        others = [name for name in PLANNER_NAMES if name != RL_PLANNER]  # see tests.test_training
        self.assertEqual([make_planner(name, config).name for name in others], others)
        self.assertIn(DEFAULT_PLANNER, PLANNER_NAMES)
        # The tiny plant has no policy; the variant with limits has the small plant's.
        self.assertEqual(default_planner(config), "family_batch")
        limited = load(ROOT / "configs" / "small_limited.toml")
        self.assertEqual(default_planner(limited), DEFAULT_PLANNER)
        with self.assertRaisesRegex(ValueError, "No planner is named 'best': the planners are"):
            make_planner("best", config)
