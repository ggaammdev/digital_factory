"""Tests for the CLI's autopilot, with the scripted chat model from test_agent."""

import io
import os
import signal
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from langchain_core.messages import AIMessage

from digital_factory.v1.agent import control
from digital_factory.v1.agent.control import FactoryAgent, is_autopilot
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.decision_log import DecisionLog
from digital_factory.v1.plant.config import DEFAULT_CONFIG_PATH
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.history import History
from digital_factory.v1.ui.cli import main, parse_autopilot_command, run_autopilot
from tests.v1.test_agent import SYSTEM, ScriptedChatModel, tool_call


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
        self.state = EmulatedPlant()

    def run_autopilot(self, llm, ticks, **kwargs):
        self.llm = llm
        self.agent = FactoryAgent(PlantTools(self.state), SYSTEM, llm=llm)
        out = io.StringIO()
        with redirect_stdout(out):
            run_autopilot(self.agent, ticks, "user", "session", **kwargs)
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

    def test_with_no_fallback_rule_stops_after_a_failed_turn(self):
        output = self.run_autopilot(ScriptedChatModel(replies=[]), 5, fallback=None)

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


class TestCliMain(unittest.TestCase):
    def setUp(self):
        # The command line writes factory.db to the working directory: keep it out of the project.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cwd = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, cwd)

    def run_main(self, argv, inputs, replies=()):
        """Run the command line with these arguments, typed lines and scripted replies."""
        llm = ScriptedChatModel(replies=list(replies))
        out = io.StringIO()
        with (
            # Replaces the real Claude: nothing here reaches the Anthropic API.
            patch.object(control, "make_claude", lambda model, **kw: llm),
            patch("sys.argv", ["digital_factory", *argv]),
            patch("builtins.input", side_effect=inputs),
            redirect_stdout(out),
        ):
            main()
        return out.getvalue()

    def test_seed_reaches_the_plant_and_the_banner(self):
        output = self.run_main(["--seed", "7"], ["exit"])

        self.assertIn("Seed: 7", output)
        self.assertEqual(History("factory.db").run_info()["seed"], "7")

    def test_config_file_defines_the_plant(self):
        config = DEFAULT_CONFIG_PATH.read_text()
        with open("plant.toml", "w") as f:
            f.write(config.replace("starting_cash = 5000.0", "starting_cash = 7000.0"))

        output = self.run_main(["--config", "plant.toml"], ["status", "exit"])

        self.assertIn("Cash: $7000.00", output)

    def test_the_fallback_rule_runs_the_ticks_of_failed_turns(self):
        output = self.run_main(["--autopilot", "5", "--fallback", "idle"], ["exit"])

        self.assertIn("with idle as the fallback rule", output)
        self.assertEqual(output.count("[Fallback] The turn failed, so the fallback rule ran"), 3)
        self.assertIn("Stopped after 3 of 5 ticks: the agent failed 3 ticks in a row.", output)
        rows = DecisionLog("factory.db").read()
        self.assertEqual(
            [(r["tick"], r["who"], r["mode"]) for r in rows if r["mode"] == "fallback"],
            [
                (0, "rule:idle", "fallback"),
                (1, "rule:idle", "fallback"),
                (2, "rule:idle", "fallback"),
            ],
        )

    def test_turns_are_recorded_in_the_decision_log(self):
        self.run_main([], ["hello", "exit"], [AIMessage(content="Hello.")])

        (decision,) = DecisionLog("factory.db").read()
        self.assertEqual(
            (decision["mode"], decision["prompt"], decision["note"]),
            ("supervised", "hello", "Hello."),
        )


if __name__ == "__main__":
    unittest.main()
