"""Tests for closed-loop control with a fallback rule, with the scripted model from test_agent.

Nothing here calls Claude.
"""

import os
import tempfile
import unittest
from typing import List

from langchain_core.messages import AIMessage
from pydantic import Field

from digital_factory.v1.agent.autopilot import (
    ClosedLoop,
    closed_loop_stop_reason,
    closed_loop_tick,
    fallback_rule,
)
from digital_factory.v1.agent.control import FactoryAgent, autopilot_prompt
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.decision_log import DecisionLog
from digital_factory.v1.plant.emulated import EmulatedPlant
from tests.v1.test_agent import SYSTEM, ScriptedChatModel


class FlakyChatModel(ScriptedChatModel):
    """The scripted model, except that the calls numbered in `fail` (from 1) raise, as an
    overloaded API would."""

    fail: List[int] = Field(default_factory=list)

    def fail_now(self, messages):
        if len(self.calls) + 1 in self.fail:
            self.calls.append(list(messages))
            raise RuntimeError("Overloaded")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.fail_now(messages)
        return super()._generate(messages, stop, run_manager, **kwargs)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self.fail_now(messages)
        yield from super()._stream(messages, stop, run_manager, **kwargs)


class TestClosedLoopTick(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = os.path.join(tmp.name, "plant.db")
        self.plant = EmulatedPlant(seed=0)
        self.log = DecisionLog(db)

    def run_loop(self, llm, ticks):
        """Closed-loop control with the default fallback for up to `ticks` ticks: the loop, each
        tick's events, and the stop reason."""
        self.llm = llm
        agent = FactoryAgent(PlantTools(self.plant), SYSTEM, llm=llm, decisions=self.log)
        loop, steps = ClosedLoop(session_id="s"), []
        for step in range(1, ticks + 1):
            steps.append(
                list(closed_loop_tick(agent, step, ticks, fallback_rule("match_forecast"), loop))
            )
            if reason := closed_loop_stop_reason(agent, loop, steps[-1]):
                return loop, steps, reason
        return loop, steps, None

    def prompts(self):
        """The message that started each turn, as Claude received it."""
        return [call[-1].text for call in self.llm.calls]

    def test_the_rule_runs_the_tick_of_a_failed_turn_and_the_agent_hears_of_it(self):
        llm = FlakyChatModel(replies=[AIMessage("Waiting."), AIMessage("Back.")], fail=[2])

        loop, steps, reason = self.run_loop(llm, 3)

        self.assertIsNone(reason)
        self.assertEqual(self.plant.factory_clock, 3)  # the plant still ticked on tick 2
        self.assertEqual([e.kind for e in steps[1]], ["error", "fallback"])
        self.assertEqual((loop.agent_ticks, loop.fallback_ticks, loop.in_a_row), (2, 1, 0))
        self.assertEqual(
            self.prompts()[2],
            "The fallback rule ran the last 1 tick because your turn failed. "
            + autopilot_prompt(3, 3),
        )
        rows = [(r["tick"], r["who"].split(":")[0], r["mode"]) for r in self.log.read()]
        self.assertEqual(
            rows,
            [
                (0, "agent", "closed-loop"),
                (1, "agent", "closed-loop"),  # the failed turn
                (1, "rule", "fallback"),
                (2, "agent", "closed-loop"),  # from the state at tick 2, not the failed turn's
            ],
        )
        failed, fallback = self.log.read()[1:3]
        self.assertEqual(failed["note"], "The turn failed: Overloaded")
        self.assertEqual(fallback["who"], "rule:match_forecast")
        self.assertEqual((fallback["prompt"], fallback["note"]), (None, steps[1][-1].text))

    def test_three_failures_in_a_row_stop_the_run(self):
        loop, steps, reason = self.run_loop(ScriptedChatModel(replies=[]), 5)

        self.assertEqual(reason, "the agent failed 3 ticks in a row")
        self.assertEqual((len(steps), self.plant.factory_clock), (3, 3))
        self.assertEqual((loop.agent_ticks, loop.fallback_ticks), (0, 3))
        self.assertTrue(self.prompts()[2].startswith("The fallback rule ran the last 2 ticks"))
        modes = [r["mode"] for r in self.log.read() if r["who"] == "rule:match_forecast"]
        self.assertEqual(modes, ["fallback"] * 3)


if __name__ == "__main__":
    unittest.main()
