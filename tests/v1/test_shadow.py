"""Tests for shadow mode: the agent decides on a copy of the plant while a rule runs it.

The agent is the scripted stand-in model; nothing calls Claude.
"""

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from digital_factory.v1.decision_log import DecisionLog, DecisionRecord, action_entry
from digital_factory.v1.evaluation.harness import RunSpec, run_agent_in_shadow, run_rule
from digital_factory.v1.evaluation.shadow import SHADOW_PREFIX, ShadowPlant, compare
from digital_factory.v1.plant.config import load
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.history import History
from digital_factory.v1.plant.interface import Action, ActionResult
from tests.v1.test_agent import ScriptedChatModel, tool_call

COMPLEX = load(Path(__file__).resolve().parents[2] / "configs" / "complex.toml")
HISTORY_TABLES = (
    "factory_history",
    "job_history",
    "sales_history",
    "product_history",
    "machine_history",
)
START_A = {"order_id": "S1", "qty": 4, "product": "A", "machine": "M2"}


def history(db_path):
    """Every row of the plant's history tables, by table."""
    with closing(sqlite3.connect(db_path)) as conn:
        return {
            table: conn.execute(f"SELECT * FROM {table} ORDER BY 1, 2").fetchall()
            for table in HISTORY_TABLES
        }


class TestShadowPlant(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = os.path.join(tmp.name, "plant.db")

    def test_a_clone_writes_no_history_and_has_the_same_future(self):
        real = EmulatedPlant(COMPLEX, seed=2, history=History(self.db))
        copy = real.clone()
        for _ in range(30):
            copy.tick()
            real.tick()

        self.assertIsNone(copy.history)
        self.assertEqual(copy.snapshot(), real.snapshot())
        self.assertEqual(len(history(self.db)["factory_history"]), 30)  # the real plant's only

    def test_the_agent_acts_on_a_copy_made_at_each_tick(self):
        real = EmulatedPlant(COMPLEX, seed=0, history=History(self.db))
        shadow = ShadowPlant(real)

        result = shadow.apply(Action("start_job", START_A))

        self.assertTrue(result.ok)
        self.assertTrue(result.message.startswith(SHADOW_PREFIX + "Job S1 started"))
        self.assertEqual(len(shadow.snapshot().jobs), 1)
        self.assertEqual(real.active_jobs, [])  # nothing reached the real plant
        shadow.tick()
        self.assertEqual(real.factory_clock, 0)  # it only ended the agent's turn
        real.tick()
        self.assertEqual(shadow.snapshot(), real.snapshot())


class TestShadowRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name)

    def test_the_real_plant_runs_as_the_driver_alone_would_run_it(self):
        spec = RunSpec(COMPLEX, 0, 4)
        alone = run_rule(spec, "match_forecast", runs_dir=self.runs).result
        # Two turns, then the scripted model has no reply left: turns 3 and 4 fail,
        # and the agent goes on after each (it stops only after three in a row).
        llm = ScriptedChatModel(
            replies=[tool_call("start_job", START_A), AIMessage("Started S1."), AIMessage("Wait.")]
        )

        result = run_agent_in_shadow(
            spec, "claude-haiku-5-5", "match_forecast", runs_dir=self.runs, llm=llm
        ).result

        folder = self.runs / "complex__shadow-claude-haiku-5-5-vs-match_forecast__seed0"
        db = str(folder / "plant.db")
        self.assertEqual(
            history(db),
            history(str(self.runs / "complex__rule-match_forecast__seed0" / "plant.db")),
        )
        self.assertEqual(result["metrics"], alone["metrics"])
        self.assertEqual((result["ticks_completed"], result["complete"]), (2, False))
        self.assertEqual((result["stop_reason"], result["driver"]), (None, "match_forecast"))
        self.assertEqual(result["comparison"]["ticks"], 2)  # failed turns aren't compared
        self.assertTrue(result["finished_at"] and "commit" in result)
        self.assertIn("[Shadow mode: recorded, not applied]", llm.calls[0][0].text)
        self.assertTrue(llm.calls[1][-1].content.startswith(SHADOW_PREFIX + "Job S1 started"))
        self.assertIsInstance(llm.calls[1][-1], ToolMessage)

        rows = DecisionLog(db).read()
        agent = [row for row in rows if row["mode"] == "shadow"]
        driver = [row for row in rows if row["who"] == "rule:match_forecast"]
        self.assertEqual([row["tick"] for row in agent], [0, 1, 2, 3])
        self.assertEqual([row["tick"] for row in driver], [0, 1, 2, 3])
        self.assertEqual(
            agent[0]["prompt"], "Autopilot, shadow mode (1 of 4): decide for this tick."
        )
        self.assertEqual([(a["ok"], a["applied"]) for a in agent[0]["actions"]], [(True, False)])
        self.assertTrue(agent[2]["note"].startswith("The turn failed"))
        self.assertTrue(agent[3]["note"].startswith("The turn failed"))
        self.assertTrue(all(row["mode"] == "closed-loop" for row in driver))

    def test_the_agent_stops_after_three_failed_turns_in_a_row(self):
        spec = RunSpec(COMPLEX, 0, 6)
        llm = ScriptedChatModel(replies=[AIMessage("Wait.")])  # turn 1 replies; turns 2 on fail

        result = run_agent_in_shadow(
            spec, "claude-haiku-5-5", "match_forecast", runs_dir=self.runs, llm=llm
        ).result

        self.assertEqual(result["stop_reason"], "the agent failed 3 ticks in a row")
        self.assertEqual((result["ticks_completed"], result["complete"]), (1, False))
        self.assertEqual(result["comparison"]["ticks"], 1)  # turn 1; turns 2 to 4 failed
        db = self.runs / "complex__shadow-claude-haiku-5-5-vs-match_forecast__seed0" / "plant.db"
        rows = DecisionLog(str(db)).read()
        self.assertEqual(len([row for row in rows if row["who"] == "rule:match_forecast"]), 6)


class TestCompare(unittest.TestCase):
    def test_compare_gives_the_hand_calculated_numbers(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = os.path.join(tmp.name, "plant.db")
        log = DecisionLog(db)
        snapshot = EmulatedPlant(COMPLEX, seed=0).snapshot()

        def start(product, qty, ok=True):
            return Action("start_job", {"order_id": "x", "qty": qty, "product": product}), ok

        def record(tick, who, mode, actions, note="."):
            entries = [
                action_entry(action, ActionResult(ok, ""), mode != "shadow")
                for action, ok in actions
            ]
            log.record(
                DecisionRecord(who, mode, replace(snapshot, tick=tick), note, actions=entries)
            )

        repair = (Action("repair_machine", {"machine": "M1"}), True)
        record(0, "agent:m", "shadow", [start("A", 4), start("B", 2)])
        record(0, "rule:r", "closed-loop", [start("A", 4), start("B", 2)])
        record(1, "agent:m", "shadow", [start("A", 3), start("A", 20, ok=False), repair], "One.")
        record(1, "rule:r", "closed-loop", [start("A", 6), start("B", 1)])
        record(2, "agent:m", "shadow", [], "Two.")
        record(2, "rule:r", "closed-loop", [start("A", 2)])
        record(3, "rule:r", "closed-loop", [start("A", 5)])  # the agent had stopped

        result = compare(db)

        self.assertEqual((result.agent, result.driver, result.ticks), ("agent:m", "rule:r", 3))
        self.assertAlmostEqual(result.same_pct, 100 / 3)  # only tick 0 agrees
        self.assertAlmostEqual(result.mean_abs_difference, (0 + 4 + 2) / (3 * 2))
        self.assertEqual((result.agent_actions, result.refused), (5, 1))
        self.assertEqual(
            [(t.tick, t.difference, t.note) for t in result.largest],
            [(1, 4, "One."), (2, 2, "Two.")],
        )
        self.assertEqual(
            (result.largest[0].agent, result.largest[0].driver),
            ({"A": 3, "B": 0}, {"A": 6, "B": 1}),
        )


if __name__ == "__main__":
    unittest.main()
