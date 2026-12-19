"""Tests for the CLI's autopilot, with the scripted chat model from test_agent."""

import io
import os
import signal
import tempfile
import unittest
from contextlib import redirect_stdout

from langchain_core.messages import AIMessage

from digital_factory.agent.control import FactoryAgent, is_autopilot
from digital_factory.agent.tools import PlantTools
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.ui.cli import parse_autopilot_command, run_autopilot
from tests.test_agent import SYSTEM, ScriptedChatModel, tool_call


class InterruptedChatModel(ScriptedChatModel):
    """Presses Ctrl+C (sends SIGINT) the first time it is asked for a reply."""

    interrupted: bool = False

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        if not self.interrupted:
            self.interrupted = True
            signal.raise_signal(signal.SIGINT)
        yield from super()._stream(messages, stop, run_manager, **kwargs)


class TestCliAutopilot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = EmulatedPlant(db_path=os.path.join(tmp.name, "factory.db"))

    def run_autopilot(self, llm, ticks):
        self.llm = llm
        self.agent = FactoryAgent(PlantTools(self.state), SYSTEM, llm=llm)
        out = io.StringIO()
        with redirect_stdout(out):
            run_autopilot(self.agent, ticks, "user", "session")
        return out.getvalue()

    def test_runs_one_turn_per_tick(self):
        output = self.run_autopilot(
            ScriptedChatModel(
                replies=[
                    tool_call("start_job", {"order_id": "AUTO_1", "qty": 2}),
                    AIMessage(content="Started AUTO_1."),
                    AIMessage(content="Waiting."),
                ]
            ),
            2,
        )

        self.assertEqual(self.state.factory_clock, 2)
        self.assertIn('-> start_job({"order_id": "AUTO_1", "qty": 2})', output)
        self.assertIn("<- Job AUTO_1 started.", output)
        self.assertIn("Started AUTO_1.", output)
        self.assertIn("Manager: Waiting.", output)
        self.assertIn("[Autopilot] Finished 2 ticks.", output)
        prompts = [m for m in self.agent.history("user", "session") if m.type == "human"]
        self.assertEqual(
            [m.content for m in prompts],
            [
                "Autopilot (1 of 2): manage the factory for this tick.",
                "Autopilot (2 of 2): manage the factory for this tick.",
            ],
        )
        self.assertTrue(all(is_autopilot(m) for m in prompts))

    def test_stops_after_a_failed_turn(self):
        output = self.run_autopilot(ScriptedChatModel(replies=[]), 5)

        self.assertEqual(len(self.llm.calls), 1)
        self.assertIn("[Autopilot] Stopped after 1 of 5 ticks: the turn failed.", output)

    def test_ctrl_c_finishes_the_current_tick_then_stops(self):
        output = self.run_autopilot(
            InterruptedChatModel(
                replies=[
                    tool_call("get_status", {}),
                    AIMessage(content="All steady."),
                    AIMessage(content="Never sent."),
                ]
            ),
            3,
        )

        self.assertIn("Stopping after this tick", output)
        self.assertIn("[Autopilot] Stopped by you after 1 of 3 ticks.", output)
        self.assertEqual(self.state.factory_clock, 1)
        # The interrupted tick ran to the end: its tool call has its result
        # and Claude's closing reply.
        history = self.agent.history("user", "session")
        self.assertEqual([m.type for m in history], ["human", "ai", "tool", "ai"])
        self.assertEqual(history[-1].text, "All steady.")
        # Ctrl+C works as usual again once the autopilot is over.
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_autopilot_command(self):
        self.assertEqual(parse_autopilot_command("autopilot 5"), 5)
        self.assertEqual(parse_autopilot_command("Autopilot 12"), 12)
        self.assertIsNone(parse_autopilot_command("autopilot"))
        self.assertIsNone(parse_autopilot_command("autopilot 0"))
        self.assertIsNone(parse_autopilot_command("autopilot five"))
        self.assertIsNone(parse_autopilot_command("run the autopilot 5"))


if __name__ == "__main__":
    unittest.main()
