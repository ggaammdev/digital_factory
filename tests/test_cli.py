"""Offline tests for the command line: the commands, the autopilot and messages to Claude, whom the
scripted model of test_agent stands in for. Nothing here calls the Claude API, and what the command
line stores goes to a temporary folder."""

import io
import os
import re
import signal
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from digital_factory.agent import conversation
from digital_factory.agent.claude import make_claude
from digital_factory.decision_log import DecisionLog
from digital_factory.policies.loop import ControlLoop
from digital_factory.ui.cli import main
from digital_factory.ui.session import CONFIG_VARIABLE, new_operator
from tests.test_agent import (
    CLAUDE,
    CONFIGS,
    OVERLOADED,
    SMALL,
    MockClaudeAPI,
    ScriptedChatModel,
    tool_calls,
)

FIXED = ["--seed", "0", "--planner", "hand_set"]  # it needs no PyTorch, so it starts sooner


class InterruptedChatModel(ScriptedChatModel):
    """Presses Ctrl+C (sends SIGINT) when it is asked for its second reply."""

    def _next_reply(self, messages):
        if len(self.calls) == 1:
            signal.raise_signal(signal.SIGINT)
        return super()._next_reply(messages)


class CommandLineTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(chdir(folder.name))  # factory.db goes to the working directory
        self.enterContext(patch.dict(os.environ))
        for name in [n for n in os.environ if n.startswith("ANTHROPIC_") or n == CONFIG_VARIABLE]:
            del os.environ[name]
        os.environ["HOME"] = folder.name  # no login of the developer's is there

    def run_main(self, argv, inputs, *replies, llm=None):
        """What the command line prints, with these arguments, typed lines and scripted replies."""
        self.llm, out = llm or ScriptedChatModel(replies=list(replies)), io.StringIO()
        with (
            # Replaces the real Claude: nothing here reaches the Anthropic API.
            patch.object(conversation, "make_claude", lambda model: self.llm),
            patch("builtins.input", side_effect=[*inputs, "exit"]),
            redirect_stdout(out),
        ):
            main(argv)
        return out.getvalue()

    def refused(self, argv):
        """What the command line says when it doesn't start."""
        with redirect_stderr(io.StringIO()) as said, self.assertRaises(SystemExit) as end:
            self.run_main(argv, [])
        self.assertEqual(end.exception.code, 2)
        return said.getvalue()


class TestWithoutCredentials(CommandLineTest):
    def test_everything_but_a_message_works_and_a_message_says_what_is_missing(self):
        api = MockClaudeAPI([])
        claude = make_claude("claude-opus-5-5", http_client=api.client())

        output = self.run_main(
            ["--autopilot", "20", "--seed", "0"],
            ["step", "", "autopilot 2", "autopilot 501", "autopilot", "Hello", "status", "locks"],
            llm=claude,
        )

        self.assertIn(
            "Plant: small_cover18, an emulated plant. Seed: 0.\nStock cover: 18 ticks.\n"
            "Planner: rl, a reinf",
            output,
        )
        self.assertEqual(output.count("\nTick "), 20 + 1 + 2 + 1)  # and the status
        self.assertIn("\n[Autopilot] Finished 20 ticks.\n[Autopilot] In all: 4", output)
        self.assertEqual(output.count("Type 'autopilot N', with N the ticks to run"), 2)
        self.assertIn("Claude's turn failed: No credentials for Claude were found. Set", output)
        self.assertIn("or log in with `ant auth login`", output)
        self.assertEqual(api.requests, [])
        self.assertIn("\nTick 23. Cash $", output)
        self.assertTrue(output.endswith("\nStock cover: 18 ticks.\nNo job is locked or held.\n"))
        rows = DecisionLog("factory.db").read()
        self.assertEqual([r["tick"] for r in rows if r["who"] == "planner:rl"], [*range(24)])


class TestMessages(CommandLineTest):
    def test_a_job_claude_moves_is_locked_until_it_is_dropped(self):
        waiting = [j for j in new_operator(SMALL, "hand_set", 0).loop.plant.snapshot().jobs][-1]
        move = {"job": waiting.id, "machine": waiting.machine, "position": 0}

        output = self.run_main(
            FIXED,
            [f"Make {waiting.id} next", "locks", f" Drop {waiting.id.lower()} ", "locks",
             f"drop {waiting.id}", "drop"],
            tool_calls(("get_overview", {}), ("move_job", move)), AIMessage("It is next now."),
        )  # fmt: skip

        self.assertIn('\n  -> get_overview({})\n  -> move_job({"job": ', output)
        self.assertIn(f"\n  <- Job {waiting.id} moved to {waiting.machine}", output)
        self.assertNotIn("<- Tick 0", output)  # what it read isn't printed
        self.assertIn("\nClaude: It is next now.\n", output)
        self.assertRegex(output, rf"\n{waiting.id} {waiting.machine} pos 0 locked, .*\nLock of ")
        self.assertIn(f"Lock of {waiting.id} dropped: the planner", output)
        self.assertIn(f"\nNo job is locked or held.\n{waiting.id} isn't locked. Type 'l", output)
        self.assertIn("\nType 'drop' and the job's id, such as 'drop J12'.\n", output)

    def test_the_ticks_claude_sets_run_after_its_reply_even_when_the_turn_fails(self):
        set_ticks = tool_calls(("start_autopilot", {"ticks": 3}), text="Right.")
        output = self.run_main(
            FIXED, ["Run 3 ticks", "And 3 more"],
            set_ticks, AIMessage("They run now."), set_ticks, OVERLOADED,
        )  # fmt: skip

        self.assertIn('Claude: Right.\n  -> start_autopilot({"ticks": 3})\n  <- Autopilot', output)
        run = "\n[Autopilot] Running 3 ticks. Press Ctrl+C to pause.\nTick   "
        self.assertIn(f"\nClaude: They run now.{run}0 |", output)
        self.assertIn(f"\nClaude's turn failed: overloaded{run}3 |", output)
        self.assertEqual(output.count("[Autopilot] Finished 3 ticks."), 2)

    def test_ctrl_c_breaks_a_turn_off_and_the_next_message_starts_a_new_conversation(self):
        llm = InterruptedChatModel(
            replies=[tool_calls(("start_autopilot", {"ticks": 3})), AIMessage("Not said."),
                     AIMessage("Hello.")]
        )  # fmt: skip

        output = self.run_main(FIXED, ["Run 3 ticks", "Hello"], llm=llm)

        self.assertIn("Interrupted at tick 0. A change Claude had made stands", output)
        self.assertTrue(output.endswith("Claude: Hello.\n"))
        self.assertNotIn("[Autopilot] Running", output)
        self.assertEqual([message.type for message in llm.calls[-1]], ["system", "human"])
        self.assertIn("isn't running.\n\nHello", llm.calls[-1][-1].text)
        self.assertEqual(DecisionLog("factory.db").read()[-1]["who"], f"agent:{type(llm).__name__}")


class TestAutopilot(CommandLineTest):
    def test_ctrl_c_pauses_after_the_current_tick(self):
        def interrupted(loop):
            if loop.plant.snapshot().tick == 1:
                signal.raise_signal(signal.SIGINT)
            step(loop)

        step = ControlLoop.step
        with patch.object(ControlLoop, "step", interrupted):
            output = self.run_main([*FIXED, "--autopilot", "5"], ["step"])

        self.assertIn("\n[Autopilot] Pausing after this tick.", output)
        self.assertIn("[Autopilot] Paused by you after 2 of 5 ticks.", output)
        self.assertIn("\nTick   2 |", output)  # stepped by hand after it
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_a_failure_of_the_planner_or_the_plant_ends_the_command(self):
        with (
            patch.object(ControlLoop, "step", side_effect=RuntimeError("the feed is down")),
            self.assertRaises(SystemExit) as end,
        ):
            self.run_main([*FIXED, "--autopilot", "5"], [])

        # A message as the exit code is printed to standard error, with a status of 1.
        self.assertEqual(
            end.exception.code,
            "Stopped in tick 0: the planner or the plant failed (RuntimeError: the feed is down).",
        )

    def test_so_does_one_in_a_tool_of_claudes_also_when_ctrl_c_breaks_the_turn_off(self):
        replies = [tool_calls(("repair_machine", {"machine": "M01"})), AIMessage("It failed.")]
        for model in (ScriptedChatModel, InterruptedChatModel):
            failure = RuntimeError("the feed is down")
            with (
                self.subTest(model.__name__),
                patch.object(ControlLoop, "_plan_again", side_effect=failure),
                self.assertLogs("digital_factory.agent", "ERROR"),
                self.assertRaises(SystemExit) as end,
            ):
                self.run_main(FIXED, ["Repair M01"], llm=model(replies=list(replies)))
            self.assertIn("Stopped during Claude's turn: the planner or", end.exception.code)


class TestStart(CommandLineTest):
    def test_a_plant_without_a_policy_runs_on_family_batch_until_its_orders_end(self):
        Path("orders.csv").write_text("tick,sku,qty,due_in,price\n1,F001-001,5,9,90\n")
        orders = '[orders]\nsource = "csv"\npath = "orders.csv"\n'
        text = f'extends = "{CONFIGS / "small.toml"}"\nname = "short"\n{orders}'
        Path("short.toml").write_text(text)

        output = self.run_main(["--config", "short.toml"], ["autopilot 5", "step", "autopilot 1"])

        self.assertIn("Planner: family_batch, since there is no trained policy of this", output)
        training = "python -m digital_factory.training --config short.toml"
        self.assertIn(f"\n  {training}\n", output)
        stops = (
            "[Autopilot] Stopped after 1 of 5 ticks",
            "No tick was worked",
            "The autopilot can't",
        )
        for line in stops:
            self.assertRegex(output, rf"\n{re.escape(line)}.*the order history ends at tick 1")
        said = self.refused(["--config", "short.toml", "--planner", "rl"])
        self.assertIn("There is no policy 'short' for the RL planner. Train one with", said)
        self.assertIn(f"`{training}`", said)
        self.assertIn("--autopilot takes 1 to 500 ticks", self.refused(["--autopilot", "501"]))

    def test_review_starts_the_command_line_of_claude_s_review(self):
        output = self.run_main(["--review", "--seed", "7"], ["Go on"], AIMessage("Fine."))

        self.assertIn("Seed: 7", output)
        self.assertIn("Planner: family_batch. Its schedule is reviewed by", output)
        self.assertIn("Manager: Fine.", output)
        self.assertEqual(
            {row["who"] for row in DecisionLog("factory.db").read()},
            {"planner:family_batch", CLAUDE},
        )


if __name__ == "__main__":
    unittest.main()
