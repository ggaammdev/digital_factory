"""Tests for the operator's tools, on a control loop: what a change does and its answer says, that
no tool moves the clock, the write-back limits, what is noted for the decision log, and the size
of it all on the large plant. The hand-made states are on the tiny plant of `tests.test_plant`
(5 units a tick, and a tick to change over)."""

import re
import unittest

from langchain_core.tools import StructuredTool

from digital_factory.agent.answers import RESULT_LIMIT
from digital_factory.agent.operator_tools import OperatorTools
from digital_factory.agent.tools import REFUSED_BY_LIMITS
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.policies.base import PlannerSettings
from digital_factory.policies.locks import Lock
from digital_factory.policies.loop import ControlLoop
from digital_factory.policies.registry import make_planner
from tests.test_planners import one_machine_for_two_families
from tests.test_plant import ROOT, PlantTest


def operator_on(plant, planner="family_batch"):
    """The operator's tools on a loop that has planned the plant's tick."""
    config = plant.config
    settings = PlannerSettings.default(config)
    return OperatorTools(ControlLoop(plant, make_planner(planner, config), settings))


def on_plant(name, planner="family_batch", ticks=0):
    """The operator's tools on one of the plants in configs/, after some ticks."""
    tools = operator_on(EmulatedPlant(load(ROOT / "configs" / f"{name}.toml"), seed=0), planner)
    for _ in range(ticks):
        tools.loop.step()
    return tools


class TestChanges(PlantTest):
    def setUp(self):
        """The planner has queued J1 to J3, a tick of work each, on M01, the only machine of G1."""
        super().setUp()
        rows = [(0, "F003-001", 5, 10, 30), (0, "F001-001", 5, 12, 30), (0, "F001-002", 5, 40, 30)]
        self.tools = operator_on(self.plant(rows, adapt=one_machine_for_two_families))
        self.loop = self.tools.loop

    def queue_now(self):
        return self.loop.plant.snapshot().machines[0].queue

    def noted(self):
        return [(action["kind"], action["ok"]) for action in self.tools.turn.actions]

    def test_a_moved_job_is_locked_and_every_read_says_so_until_the_lock_is_dropped(self):
        answer = self.tools.move_job(" j3", "m01", 0)

        self.assertEqual(
            answer,
            "Job J3 moved to M01 at position 0.\n"
            "J3 M01 pos 0 locked, F001-002 x5, for O0-3, due 40, finish 0. "
            "Before: M01 pos 2, finish 3.\n"
            "It is locked on M01: it stays there until it is made, or until drop_lock gives it "
            "back to the planner.",
        )
        self.assertEqual(self.loop.settings.locks, (Lock("J3", "M01", 0),))
        self.assertIn("\n- pos 0 locked: J3, ", self.tools.get_machine("M01"))
        self.assertIn("J3 M01 pos 0 locked", self.tools.find_orders(order="o0-3"))
        overview = self.tools.get_overview()
        self.assertIn("Autopilot: not running.\nLocked jobs", overview)
        self.assertIn("plans around them): 1\n- J3 M01 pos 0 locked, ", overview)
        self.assertIn("A person locked J3 on M01", self.tools.explain_job("J3"))
        self.assertIn("J1 is due at tick 10, stands behind 1", self.tools.explain_job("J1"))

        moved = self.tools.move_job("J2", "M01", 0)
        self.assertIn("To make room, 1 other locked job there moved back: J3 to pos 1.", moved)
        dropped = self.tools.drop_lock("j2")
        self.assertIn("Lock of J2 dropped: the planner treats it like any other job", dropped)
        self.assertEqual([lock.job for lock in self.loop.settings.locks], ["J3"])
        self.assertEqual(self.tools.drop_lock("J2"), "Job J2 isn't locked.")
        self.assertNotIn("$", moved + dropped)
        self.assertEqual(
            self.noted(),
            [("move_job", True), ("move_job", True), ("drop_lock", True), ("drop_lock", False)],
        )

    def test_a_held_job_waits_through_two_ticks_and_is_made_once_released(self):
        answer = self.tools.hold_job("J1")

        self.assertEqual(
            answer,
            "Job J1 held: M01 skips it until released.\n"
            "J1 M01 pos 0 held, F003-001 x5, for O0-1, due 10. Before: M01 pos 0, finish 0.\n"
            "Until release_job its order can't ship; it is cancelled if still open at the end of "
            "tick 30.",
        )
        self.loop.step()
        self.loop.step()
        self.assertEqual(self.queue_now(), ("J1",))  # J2 and J3 are made
        self.assertIn("A person holds J1", self.tools.explain_job("J1"))

        self.assertIn("J1 M01 pos 0, F003-001 x5, ", self.tools.release_job("J1"))
        self.loop.step()  # M01 changes over to J1's family
        self.loop.step()
        self.assertEqual(self.queue_now(), ())

    def test_a_locked_job_that_is_held_stays_locked(self):
        self.tools.move_job("J3", "M01", 1)
        self.assertIn("\nIts lock stays for when it is released.", self.tools.hold_job("J3"))
        self.assertIn("pos 1 held and locked: J3", self.tools.get_machine("M01"))
        self.assertIn("It is held too: M01 skips", self.tools.move_job("J3", "M01", 0))
        self.assertIn("\nIt is still locked on M01, until", self.tools.release_job("J3"))

    def test_the_turns_of_a_tick_are_noted_together(self):
        self.tools.begin_turn()
        turn = self.tools.turn
        self.tools.get_overview()
        self.tools.hold_job("J1")
        self.tools.begin_turn()
        self.tools.release_job("J1")
        self.tools.status_text()  # a person's: not noted

        self.assertIs(self.tools.turn, turn)
        self.assertEqual((turn.reads, turn.snapshot.tick), (["get_overview"], 0))
        self.assertEqual(turn.state["totals"]["jobs_held"], 0)  # as the first turn found it
        self.assertEqual(self.noted(), [("hold_job", True), ("release_job", True)])

        self.loop.step()
        self.tools.begin_turn()
        self.assertEqual((self.tools.turn.snapshot.tick, self.noted()), (1, []))


class TestAutopilot(PlantTest):
    def test_the_tools_only_set_the_ticks_left_to_run(self):
        tools = on_plant("small")
        loop = tools.loop
        state, settings, plan = loop.plant.snapshot(), loop.settings, loop.plan

        self.assertIn("The autopilot isn't running.", tools.pause_autopilot())
        self.assertIn("runs 1 to 500 ticks at a time, not 501", tools.start_autopilot(501))
        self.assertIn("run 20 ticks. They start when your reply is over", tools.start_autopilot(20))
        self.assertEqual(loop.remaining, 20)
        self.assertIn("in place of the 20 it had left", tools.start_autopilot(5))
        self.assertIn("\nAutopilot: 5 ticks left to run.\n", tools.get_overview())
        self.assertIn("paused with 5 ticks left", tools.pause_autopilot())
        self.assertEqual(loop.remaining, 0)

        self.assertEqual((loop.plant.snapshot(), len(loop.recent)), (state, 0))
        self.assertEqual((loop.settings, loop.plan), (settings, plan))
        self.assertEqual(
            [(a["kind"], a["ok"]) for a in tools.turn.actions],
            [("pause_autopilot", False), ("start_autopilot", False), ("start_autopilot", True)]
            + [("start_autopilot", True), ("pause_autopilot", True)],
        )

    def test_a_plant_that_cannot_go_on_says_why(self):
        tools = operator_on(self.plant([], starting_cash=4))  # less than any unit's materials
        self.assertIn("can't run a tick. The plant can't go on: nothing", tools.start_autopilot(5))
        self.assertIn("It stopped because it couldn't go on: The plant", tools.get_overview())

    def test_the_last_ticks_are_added_up_and_listed_the_newest_last(self):
        tools = on_plant("small")
        self.assertIn("No tick has been worked yet.", tools.get_recent_ticks(5))
        for _ in range(12):
            tools.loop.step()

        text = tools.get_recent_ticks(3)

        ticks = [recent.totals for recent in list(tools.loop.recent)[-3:]]
        self.assertIn("Ticks 9 to 11; tick 12 is planned", text)
        self.assertIn(f"In all: {sum(t['orders_shipped'] for t in ticks)} orders shipped", text)
        self.assertIn(f"Money: ${round(sum(t['revenue'] for t in ticks))} of sales, less ", text)
        self.assertEqual(re.findall(r"^- (\d+): ", text, re.M), ["9", "10", "11"])
        self.assertIn("from 1 to 25, not 26", tools.get_recent_ticks(26))


class TestLimitsAndSize(unittest.TestCase):
    def test_the_write_back_limits_cap_the_changes_and_nothing_else(self):
        tools = on_plant("small_limited")  # at most 3 changes a tick, and no repairs
        job = tools.plant.snapshot().jobs[-1]

        self.assertTrue(tools.repair_machine("M01").startswith(REFUSED_BY_LIMITS))
        cover = tools.set_stock_cover("F002", 40)
        self.assertIn("set to 40 ticks; it was 6.\nAt this cover it stocks 5 of the 5", cover)
        queued = sum(j.family == "F002" for j in tools.plant.snapshot().jobs)
        self.assertIn(f"The planner has planned with it: {queued} jobs (", cover)
        self.assertNotIn("$", cover)
        tools.hold_job(job.id)
        tools.move_job(job.id, job.machine, 0)
        self.assertIn("at most 3 changes a tick", tools.release_job(job.id))
        self.assertIn("Lock of", tools.drop_lock(job.id))
        self.assertIn("run 5 ticks", tools.start_autopilot(5))
        self.assertEqual(
            [action["ok"] for action in tools.turn.actions], [False, *[True] * 3, False, True, True]
        )

    def test_every_answer_on_the_large_plant_with_many_locks_is_under_6000_characters(self):
        tools = on_plant("large", "hand_set", ticks=25)
        waiting = [job for job in tools.plant.snapshot().jobs if job.state == "queued"]
        answers = [tools.move_job(job.id, job.machine, 0) for job in waiting[:30]]
        answers += [tools.hold_job(job.id) for job in waiting[::3]]
        self.assertNotIn("$", "".join(answers))
        self.assertGreater(len(tools.loop.settings.locks), 20)

        state, config = tools.plant.snapshot(), tools.plant.config
        answers += [tools.release_job(waiting[0].id), tools.drop_lock(waiting[1].id)]
        answers += [tools.set_stock_cover("F004", 48), tools.repair_machine("M01")]
        answers += [tools.get_overview(), tools.find_orders(), tools.get_recent_ticks(25)]
        answers += [tools.get_machine(machine.name) for machine in config.machines]
        answers += [tools.get_family(family.name) for family in config.families]
        answers += [tools.explain_job(job.id) for job in state.jobs]

        self.assertLess(max(map(len, answers)), RESULT_LIMIT)

    def test_each_tool_is_described_and_no_description_grows_with_the_catalog(self):
        small, large = on_plant("small"), on_plant("large")

        self.assertEqual(set(large.descriptions), set(large.functions()))
        for name, function in large.functions().items():
            tool = StructuredTool.from_function(
                function, name=name, description=large.descriptions[name], parse_docstring=True
            )
            self.assertTrue(all("description" in about for about in tool.args.values()), name)
        texts = ["".join(tools.descriptions.values()) for tools in (small, large)]
        self.assertLess(max(map(len, texts)), 6_000)
        self.assertLess(abs(len(texts[0]) - len(texts[1])), 100)
        self.assertIsNone(re.search(r"F\d{3}", texts[1]))


if __name__ == "__main__":
    unittest.main()
