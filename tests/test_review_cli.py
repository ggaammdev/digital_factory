"""Offline tests for the command line of Claude's review, with the scripted model of test_agent.
Nothing here calls Claude, and what the command line stores goes to a temporary folder."""

import io
import os
import signal
import sqlite3
import tempfile
from contextlib import chdir, closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from digital_factory.agent import conversation
from digital_factory.agent.autopilot import ClosedLoop
from digital_factory.decision_log import DecisionLog
from digital_factory.plant.history import History
from digital_factory.ui.review_cli import main, parse_autopilot_command, run_autopilot
from digital_factory.ui.session import CONFIG_VARIABLE
from tests.test_agent import CONFIGS, OVERLOADED, AgentTest, ScriptedChatModel, tool_calls

LOOK = tool_calls(("get_overview", {}))


class InterruptedChatModel(ScriptedChatModel):
    """Presses Ctrl+C (sends SIGINT) the first time it is asked for a reply."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        if not self.calls:
            signal.raise_signal(signal.SIGINT)
        yield from super()._stream(messages, stop, run_manager, **kwargs)


class TestAutopilot(AgentTest):
    def run_autopilot(self, agent, ticks):
        out = io.StringIO()
        with redirect_stdout(out):
            run_autopilot(agent, ClosedLoop(), ticks)
        return out.getvalue()

    def test_each_tick_prints_claudes_note_or_that_the_schedule_stood_and_why(self):
        job = self.waiting_job()
        agent = self.make_agent(
            LOOK, tool_calls(("hold_job", {"job": job})), AIMessage(f"Held {job}."), OVERLOADED
        )

        with self.assertLogs("digital_factory.agent", "ERROR"):
            output = self.run_autopilot(agent, 2)

        self.assertEqual(self.plant.clock, 2)
        self.assertIn("[Autopilot 1/2] Tick 0. Cash $", output)
        self.assertIn(f'  -> hold_job({{"job": "{job}"}})\n  <- Job {job} held', output)
        self.assertIn(f"\nManager: Held {job}.\n", output)
        self.assertNotIn("Machine groups", output)  # what it read isn't printed
        self.assertIn(
            "\n[Fallback] The planner's schedule stood. The turn failed: overloaded\n", output
        )
        self.assertIn("[Autopilot] Finished 2 ticks.\n[Autopilot] Tick 2.", output)

    def test_ctrl_c_finishes_the_current_tick_then_stops(self):
        agent = self.make_agent()
        agent.llm = InterruptedChatModel(replies=[LOOK, AIMessage("All steady."), AIMessage("No.")])

        output = self.run_autopilot(agent, 3)

        self.assertIn("Stopping after this tick", output)
        self.assertIn("Manager: All steady.", output)
        self.assertIn("[Autopilot] Stopped by you after 1 of 3 ticks.", output)
        self.assertEqual(self.plant.clock, 1)
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_a_failure_of_the_plant_ends_the_command_and_says_what_failed(self):
        def broken():
            raise RuntimeError("the feed is down")

        self.plant.tick = broken
        with self.assertRaises(SystemExit) as end:
            self.run_autopilot(self.make_agent(AIMessage("Fine.")), 3)

        # A message as the exit code is printed to standard error, with a status of 1.
        self.assertIn("tick 1 of 3: the planner or the plant failed", end.exception.code)
        self.assertIn("RuntimeError: the feed is down", end.exception.code)

    def test_autopilot_command(self):
        self.assertEqual(parse_autopilot_command("Autopilot 12"), 12)
        for text in ("autopilot", "autopilot 0", "autopilot five", "run the autopilot 5"):
            self.assertIsNone(parse_autopilot_command(text))


class TestMain(AgentTest):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(chdir(folder.name))  # factory.db goes to the working directory
        self.enterContext(patch.dict(os.environ))
        os.environ.pop(CONFIG_VARIABLE, None)

    def run_main(self, argv, inputs, *replies):
        """Run the command line with these arguments, typed lines and scripted replies."""
        self.llm, out = ScriptedChatModel(replies=list(replies)), io.StringIO()
        with (
            # Replaces the real Claude: nothing here reaches the Anthropic API.
            patch.object(conversation, "make_claude", lambda model: self.llm),
            patch("builtins.input", side_effect=inputs),
            redirect_stdout(out),
        ):
            main(argv)
        return out.getvalue()

    def test_a_person_can_ask_what_the_autopilot_did_and_status_changes_nothing(self):
        output = self.run_main(
            ["--seed", "7", "--autopilot", "2"],
            ["status", "", "What did you do?", "status", "exit"],
            *(AIMessage("Moved J3 ahead."), AIMessage("Nothing needed changing.")),
            AIMessage("I moved J3 ahead."),
        )

        self.assertIn("Seed: 7", output)
        self.assertIn("Manager: I moved J3 ahead.", output)
        # Tick 2 before the person's turn, tick 3 after it, neither planned yet.
        self.assertEqual(output.count("The planner this tick: nothing yet."), 2)
        self.assertIn("\nTick 3. Cash $", output)
        self.assertEqual(output.count("\nStock cover: 18 ticks.\n"), 3)  # at the start too
        self.assertEqual(len(self.llm.calls), 3)
        asked = self.llm.calls[-1][-1].text
        self.assertIn("the autopilot ran ticks 0 to 1.", asked)
        self.assertIn("- Tick 0: Moved J3 ahead.\n- Tick 1: Nothing needed changing.", asked)
        self.assertTrue(asked.endswith("\n\nWhat did you do?"))
        rows = [r for r in DecisionLog("factory.db").read() if r["who"].startswith("agent:")]
        self.assertEqual([r["mode"] for r in rows], ["closed-loop", "closed-loop", "supervised"])
        self.assertEqual([r["reads"] for r in rows], [[], [], []])
        self.assertEqual(History("factory.db").run_info()["seed"], "7")

    def test_the_options_choose_the_plant_and_the_planner_and_an_older_file_is_kept(self):
        with closing(sqlite3.connect("factory.db")) as conn:
            conn.execute("PRAGMA user_version = 4")
        os.environ[CONFIG_VARIABLE] = str(CONFIGS / "small_limited.toml")

        with self.assertLogs("digital_factory.plant.history", "WARNING"):
            output = self.run_main(
                ["--planner", "first_come"], ["Go on", "exit"], AIMessage("Fine.")
            )

        self.assertIn("Plant: small_limited", output)
        self.assertTrue(os.path.exists("factory.db.bak-4"))
        self.assertEqual(DecisionLog("factory.db").read()[0]["who"], "planner:first_come")
        output = self.run_main(["--config", str(CONFIGS / "small.toml")], ["exit"])
        self.assertIn("Plant: small,", output)

    def test_no_message_is_sent_once_the_order_history_has_ended(self):
        Path("orders.csv").write_text("tick,sku,qty,due_in,price\n1,F001-001,5,9,90\n")
        orders = '[orders]\nsource = "csv"\npath = "orders.csv"\n'
        Path("short.toml").write_text(f'extends = "{CONFIGS / "small.toml"}"\n{orders}')

        output = self.run_main(
            ["--config", "short.toml"], ["Go on", "Go on", "exit"], *[AIMessage("Fine.")] * 2
        )

        self.assertEqual((output.count("Manager: Fine."), len(self.llm.calls)), (1, 1))
        self.assertIn("Not sent, since each message is a tick", output)
        self.assertIn("the order history ends at tick 1", output)
