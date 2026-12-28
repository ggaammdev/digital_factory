"""Offline tests for shadow mode: Claude reviews a copy of the small plant while a planner runs it.

Claude is the scripted model of test_agent. Nothing here calls Claude.
"""

import logging
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path

from langchain_core.messages import AIMessage

from digital_factory.agent.tools import REFUSED_BY_LIMITS, SHADOW_PREFIX, PlantTools
from digital_factory.decision_log import DecisionLog, DecisionRecord, action_entry
from digital_factory.evaluation.metrics import compute
from digital_factory.evaluation.runner import run_planner
from digital_factory.evaluation.shadow import ShadowPlant, TickChanges, compare, run_shadow
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import TABLES, History
from digital_factory.plant.interface import Action, ActionResult
from digital_factory.policies.base import PlannerSettings
from tests.test_agent import (
    CLAUDE,
    CONFIGS,
    OVERLOADED,
    PLANNER,
    PLANS,
    SMALL,
    AgentTest,
    tool_calls,
)

SETTINGS = PlannerSettings.default(SMALL)


def stored(db_path):
    """The plant's history, every row by table, and the planner's rows of the decision log."""
    with closing(sqlite3.connect(db_path)) as conn:
        rows = {name: conn.execute(f"SELECT * FROM {name}").fetchall() for name in TABLES}
    rows["run_info"] = [row for row in rows["run_info"] if row[0] != "started_at"]
    decisions = [row for row in DecisionLog(db_path).read() if row["who"] == PLANS]
    return rows, [{**row, "created_at": None} for row in decisions]


class TestShadowRun(AgentTest):
    def setUp(self):
        super().setUp()
        self.db = self.decisions.db_path
        self.real = EmulatedPlant(SMALL, seed=0, history=History(self.db))
        self.plant = ShadowPlant(self.real)  # what the agent is given

    def run_shadow(self, *replies, ticks, stop=None):
        """A shadow run whose agent answers with `replies`, and fails once there are none left."""
        logging.disable(logging.ERROR)  # a failed turn is logged as an error
        self.addCleanup(logging.disable, logging.NOTSET)
        self.agent = self.make_agent(*replies, planner=None)
        return run_shadow(self.agent, PLANNER, SETTINGS, ticks, self.decisions, stop)

    def assert_the_planner_ran_alone(self, ticks):
        """The run's file holds what the planner's own run on the seed writes."""
        alone = str(Path(self.db).with_name("alone.db"))
        plant = EmulatedPlant(SMALL, seed=0, history=History(alone))
        run_planner(plant, PLANNER, ticks, DecisionLog(alone))
        self.assertEqual(stored(self.db), stored(alone))
        self.assertEqual(compute(self.db), compute(alone))

    def test_claude_reviews_a_copy_and_the_real_plant_runs_as_under_the_planner_alone(self):
        job = self.waiting_job()
        look = tool_calls(("get_overview", {}))
        changes = tool_calls(
            ("hold_job", {"job": job}),
            ("set_stock_cover", {"family": "F002", "ticks": 40}),
            ("move_job", {"job": "J999", "machine": "M01", "position": 0}),
        )

        run = self.run_shadow(
            changes, look, AIMessage(f"Held {job}."), look, AIMessage("Nothing to change."),
            changes, OVERLOADED, AIMessage("Quiet."),
            ticks=4,
        )  # fmt: skip

        self.assert_the_planner_ran_alone(4)
        self.assertIsNone(run.stop_reason)
        self.assertEqual((run.loop.reviewed_ticks, run.loop.failed_turns), (3, 1))
        rows = [self.rows()[tick, CLAUDE] for tick in range(4)]
        self.assertEqual({row["mode"] for row in rows}, {"shadow"})
        self.assertFalse(any(a["applied"] for row in rows for a in row["actions"]))
        self.assertEqual(
            rows[2]["note"], "The turn failed: overloaded\nThe planner's schedule stood."
        )

        # Within the tick it reads the planner's schedule with its own changes in it.
        answers, overview = self.results(1), self.results(2)[-1]
        self.assertEqual([text.startswith(SHADOW_PREFIX) for text in answers], [True] * 3)
        self.assertEqual([a["ok"] for a in rows[0]["actions"]], [True, True, False])
        self.assertIn(f"The planner this tick: {self.rows()[0, PLANS]['note']}", overview)
        self.assertIn("still in force: F002 40 (own 6)", overview)
        self.assertEqual(rows[0]["state"]["totals"]["jobs_held"], 0)
        # The next tick it finds neither, the cover included, and is told so.
        (overview,) = self.results(4)
        self.assertNotIn("still in force", overview)
        self.assertEqual(rows[1]["state"]["totals"]["jobs_held"], 0)
        cover = dict(SETTINGS.stock_cover)
        self.assertEqual(rows[1]["settings"], {"stock_cover": cover, "locks": []})
        self.assertEqual(
            rows[1]["prompt"],
            "Autopilot, shadow mode (2 of 4): review this tick's schedule.\n\n"
            "Your last notes, oldest first (the changes in them were not applied):\n"
            f"- Tick 0: Held {job}.",
        )

        result = compare(self.db)
        self.assertEqual((result.ticks, result.refused), (3, 1))  # the failed turn left out
        self.assertEqual(result.most_changed, [TickChanges(0, 2, f"Held {job}.")])

    def test_three_failed_turns_in_a_row_stop_claude_and_the_planner_carries_on(self):
        run = self.run_shadow(AIMessage("Fine."), ticks=6)

        self.assertEqual(run.stop_reason, "the agent failed 3 ticks in a row")
        self.assertEqual((run.loop.reviewed_ticks, run.loop.failed_turns), (1, 3))
        self.assertEqual(len(self.llm.calls), 4)
        self.assert_the_planner_ran_alone(6)

    def test_the_callers_reason_stops_claude_and_the_planner_carries_on(self):
        run = self.run_shadow(
            *[AIMessage("Fine.")] * 6,
            ticks=6,
            stop=lambda loop: "out of money" if loop.reviewed_ticks == 2 else None,
        )

        self.assertEqual(run.stop_reason, "out of money")
        self.assertEqual(len(self.llm.calls), 2)
        self.assert_the_planner_ran_alone(6)

    def test_a_copy_of_the_shadow_shows_what_it_does_and_leaves_it_alone(self):
        self.plant.apply(Action("repair_machine", {"machine": "M01"}))
        other = self.plant.clone()
        self.assertEqual(other.snapshot(), self.plant.snapshot())
        other.apply(Action("repair_machine", {"machine": "M02"}))
        self.assertLess(other.snapshot().cash, self.plant.snapshot().cash)
        self.assertLess(self.plant.snapshot().cash, self.real.snapshot().cash)

    def test_a_change_past_the_write_back_limits_is_answered_as_the_others_are(self):
        plant = EmulatedPlant(load(CONFIGS / "small_limited.toml"), seed=0)
        answer = PlantTools(ShadowPlant(plant), SETTINGS).repair_machine("M01")
        self.assertTrue(answer.startswith(SHADOW_PREFIX + REFUSED_BY_LIMITS), answer)

    def test_an_agent_that_does_not_shadow_is_refused(self):
        self.plant = self.real
        with self.assertRaisesRegex(TypeError, "ShadowPlant"):
            self.run_shadow(ticks=1)
        self.assertEqual(self.real.clock, 0)


class TestCompare(AgentTest):
    def test_compare_gives_the_hand_counted_numbers(self):
        def record(tick, kinds, note, refused=0, who=CLAUDE, mode="shadow"):
            results = [(kind, True) for kind in kinds] + [("move_job", False)] * refused
            entries = [
                action_entry(Action(kind), ActionResult(ok, ""), mode != "shadow")
                for kind, ok in results
            ]
            self.decisions.record(DecisionRecord(who, mode, tick, {}, actions=entries, note=note))

        move, hold, cover = "move_job", "hold_job", "set_stock_cover"
        record(0, [move], "A.")
        record(0, ["queue_job"] * 9, "Queued 9 jobs.", refused=1, who=PLANS, mode="planner")
        record(1, [move, move, hold], "B.", refused=1)
        record(2, [], "C.")
        record(3, [], "D.", refused=2)  # nothing but refused changes: it changed nothing
        record(4, [move, cover], "E.")
        record(5, [move] * 4, "The turn failed: overloaded", refused=1)  # no decision
        record(6, [hold], "F.")
        record(7, [move, move], "G.")
        record(8, [hold], "H.")

        result = compare(self.decisions.db_path)

        self.assertEqual(
            result.as_dict(),
            {
                "ticks": 8,
                "unchanged_pct": 25.0,  # ticks 2 and 3 of 8
                "changes": {
                    "move_job": 6, "hold_job": 3, "release_job": 0, "repair_machine": 0,
                    "set_stock_cover": 1,
                },
                "mean_changes": 1.25,  # 10 / 8
                "refused": 3,
                "most_changed": [
                    {"tick": 1, "changes": 3, "note": "B."},
                    {"tick": 4, "changes": 2, "note": "E."},
                    {"tick": 7, "changes": 2, "note": "G."},
                    {"tick": 0, "changes": 1, "note": "A."},
                    {"tick": 6, "changes": 1, "note": "F."},
                ],
            },
        )  # fmt: skip


if __name__ == "__main__":
    unittest.main()
