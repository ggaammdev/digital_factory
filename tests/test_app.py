"""Tests for the Streamlit chat page, run headless with Streamlit's AppTest.

Claude is replaced by the scripted chat model from test_agent, so these need no credentials or
network access, and what the page stores goes to a temporary folder. AppTest doesn't draw the page
again by itself while the plant runs: `draw` does.
"""

import os
import tempfile
import threading
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from digital_factory.agent import conversation
from digital_factory.agent.claude import make_claude
from digital_factory.evaluation.metrics import compute
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.policies.base import PlannerSettings, planner_tick
from digital_factory.ui import chat, sidebar
from digital_factory.ui.formatting import md, stock_cover
from digital_factory.ui.session import CONFIG_VARIABLE, DB_PATH, SessionHistory, new_operator
from tests.test_agent import (
    CONFIGS,
    PLANNER,
    SMALL,
    MockClaudeAPI,
    ScriptedChatModel,
    tool_calls,
)

# The launcher at the repository root, as `streamlit run app.py` starts it.
APP = str(Path(__file__).resolve().parents[1] / "app.py")
SECONDS = 30  # more than anything here takes


class InTemporaryFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(chdir(folder.name))  # factory.db goes to the working directory
        self.enterContext(patch.dict(os.environ))
        for name in [n for n in os.environ if n.startswith("ANTHROPIC_") or n == CONFIG_VARIABLE]:
            del os.environ[name]
        os.environ["HOME"] = folder.name  # no login of the developer's is there


class TestChatPage(InTemporaryFolder):
    def run_app(self, *replies, config=CONFIGS / "small.toml", planner="hand_set", llm=None):
        """Start the page on a plant with seed 0, and a scripted model that gives these replies in
        order. `hand_set` needs no PyTorch; the page itself names no planner, and without a config
        it takes its own. The autopilot runs without waiting."""
        os.environ[CONFIG_VARIABLE] = str(config)
        self.llm = llm or ScriptedChatModel(replies=list(replies))

        def seeded(config, history):
            self.loop = (operator := new_operator(config, planner, 0, history)).loop
            return operator

        # Replaces the real Claude: nothing here reaches the Anthropic API.
        self.enterContext(patch.object(conversation, "make_claude", lambda model: self.llm))
        self.enterContext(patch.multiple(chat, new_operator=seeded, PACE=0.0))
        return self.draw(AppTest.from_file(APP, default_timeout=SECONDS))

    def draw(self, app):
        app.run()
        self.assertFalse(app.exception, app.exception)
        return app

    def rest(self, app):
        """Draw the page once nothing goes on any more."""
        self.assertTrue(app.session_state["worker"].wait(SECONDS))
        return self.draw(app)

    def button(self, app, name):
        """A button by its label or its key, or None."""
        return next((b for b in app.button if name in (b.label, b.key)), None)

    def click(self, app, name):
        self.assertFalse(self.button(app, name).disabled)
        self.button(app, name).click()
        return self.draw(app)

    def step(self, app):
        """Work a tick, and draw the page once it is done: a click waits for it only a moment, too
        short on a busy machine."""
        return self.rest(self.click(app, "Step"))

    def send(self, app, text):
        app.chat_input[0].set_value(text)
        return self.draw(app)

    def autopilot(self, app, ticks):
        app.sidebar.number_input[0].set_value(ticks)
        return self.click(app, "Start")

    def hold(self, tick):
        """Have the plant stand still in the middle of a tick, once it gets there: (an event that
        says it is there, an event to set for it to go on)."""
        work, there, go_on = self.loop.plant.tick, threading.Event(), threading.Event()

        def work_and_wait():
            now = self.loop.plant.clock
            work()
            if now == tick:
                there.set()
                go_on.wait(SECONDS)

        self.loop.plant.tick = work_and_wait
        self.addCleanup(go_on.set)
        return there, go_on

    def tile(self, app, label):
        return next(tile.value for tile in app.sidebar.metric if tile.label == label)

    def captions(self, block):
        return " | ".join(caption.value for caption in block.caption)

    def names(self, app):
        return [message.name for message in app.chat_message]

    def test_a_job_claude_moves_during_a_run_is_locked_until_it_is_dropped(self):
        app = self.run_app()
        self.assertIn("A planner runs this plant", app.main.markdown[0].value)
        self.rest(self.autopilot(app, 5))
        self.assertEqual((self.tile(app, "Tick"), self.names(app)), ("5", ["autopilot"]))
        self.assertEqual(app.main.markdown[0].value, "Autopilot: 5 of 5 ticks, ticks 0 to 4")
        self.assertRegex(
            self.captions(app.main), r"\d+ orders shipped.* Cash down .*  \nFinished.$"
        )

        asked, answered = self.hold(8), self.hold(9)
        self.autopilot(app, 20)
        self.assertTrue(asked[0].wait(SECONDS))
        job = self.loop.plant.snapshot().machines[0].queue[-1]  # the last one on M01
        move = {"job": job, "machine": "M01", "position": 0}
        self.llm.replies += [tool_calls(("move_job", move)), AIMessage("Done: $5 to ~$9.\nBye")]
        self.send(app, f"Make {job} next on M01")
        self.assertIn("Waiting for Claude", self.captions(app.main))
        self.assertTrue(self.button(app, "Step").disabled)
        asked[1].set()
        self.assertTrue(answered[0].wait(SECONDS))
        self.draw(app)

        self.assertEqual(self.names(app), ["autopilot", "autopilot", "user", "assistant"])
        self.assertIn("Autopilot: 4 of 20 ticks, ticks 5 to 8", [m.value for m in app.markdown])
        self.assertIn("Done: \\$5 to \\~\\$9.  \nBye", [m.value for m in app.markdown])
        (step,) = app.expander
        self.assertTrue(step.label.startswith(f"Job {job} moved to M01"), step.label)
        self.assertIn(f"**{job}** on M01, place 0, locked", [m.value for m in app.sidebar.markdown])
        queue = app.sidebar.dataframe[-1].value.set_index("Job")["Place"]
        self.assertEqual(queue[job], "0, locked")

        self.click(app, f"drop-{job}")
        answered[1].set()
        self.rest(app)

        self.assertIsNone(self.button(app, f"drop-{job}"))
        self.assertIn("No job is locked or held.", self.captions(app.sidebar))
        self.assertEqual(self.names(app)[-1], "person")
        self.assertIn(f"{job}: lock dropped. It is on M0", self.captions(app.main))
        self.assertIn("Autopilot: 20 of 20 ticks, ticks 5 to 24", [m.value for m in app.markdown])
        self.assertEqual(self.tile(app, "Tick"), "25")

    def test_only_ticks_move_the_clock_and_a_new_session_starts_over(self):
        app = self.run_app(
            tool_calls(
                ("hold_job", {"job": "J3"}),
                ("hold_job", {"job": "J99"}),
                ("get_machine", {"m": 1}),
            ),
            AIMessage("I held J3."),
            tool_calls(("start_autopilot", {"ticks": 2})),
            AIMessage(""),
        )
        self.rest(self.send(app, "Hold J3"))
        self.assertEqual(self.tile(app, "Tick"), "0")
        self.assertEqual(
            [(step.label.split(":")[0], step.icon) for step in app.expander],
            [
                ("Job J3 held", ":material/check:"),
                ("No job 'J99' is queued, held or running\\.", ":material/error:"),
                ("Look at machine ? · failed", ":material/error:"),
            ],
        )

        self.rest(self.click(app, "release-J3"))
        self.step(app)
        self.step(app)
        self.assertEqual(self.names(app)[-2:], ["person", "step"])
        self.assertIn("Stepped ticks 0 to 1: ", self.captions(app.main))
        self.assertEqual(self.tile(app, "Tick"), "2")
        self.rest(self.click(self.send(app, "Go on"), "New session"))

        self.assertEqual((self.tile(app, "Tick"), self.names(app)), ("0", []))
        self.assertFalse(app.chat_input[0].disabled)

    def test_without_credentials_all_but_claude_works_and_a_message_says_what_is_missing(self):
        api = MockClaudeAPI([])
        claude = make_claude("claude-opus-5-5", http_client=api.client())
        app = self.run_app(config="", planner=None, llm=claude)  # the page's own plant and planner
        self.assertIn(
            "Plant small\\_cover18, seed 0. Stock cover: 18 ticks. "
            "Planner rl, a reinforcement-learning planner.",
            self.captions(app.sidebar),
        )

        self.rest(self.send(app, "Hello"))
        self.assertIn("No credentials for Claude were found", app.error[0].value)
        self.step(app)

        self.assertEqual((self.tile(app, "Tick"), api.requests), ("1", []))

    def test_a_failure_of_the_planner_leaves_only_a_new_session(self):
        app = self.run_app()
        with (
            patch.object(self.loop.plant, "forecast", side_effect=RuntimeError("the feed is down")),
            self.assertLogs("digital_factory.ui.worker", "ERROR"),
        ):
            self.step(app)

        failure = "At tick 0 the planner or the plant failed \\(RuntimeError: the feed is down\\)"
        self.assertIn(failure, app.error[0].value)
        usable = [button.label for button in app.button if not button.disabled]
        self.assertEqual((usable, app.chat_input[0].disabled), (["New session"], True))
        self.click(app, "New session")
        self.step(app)
        self.assertEqual((self.tile(app, "Tick"), len(app.error)), ("1", 0))

    def test_a_plant_without_a_policy_says_so_and_where_its_orders_end_only_messages_work(self):
        Path("orders.csv").write_text("tick,sku,qty,due_in,price\n1,F001-001,5,9,90\n")
        orders = '[orders]\nsource = "csv"\npath = "orders.csv"\n'
        text = f'extends = "{CONFIGS / "small.toml"}"\nname = "short"\n{orders}'
        Path("short.toml").write_text(text)
        app = self.run_app(AIMessage("Hello."), config="short.toml", planner=None)
        self.assertIn("It runs on family\\_batch, since there is no", self.captions(app.sidebar))
        command = "python -m digital_factory.training --config short.toml"
        self.assertEqual(app.sidebar.code[0].value, command)

        self.rest(self.autopilot(app, 5))
        self.step(app)
        self.rest(self.send(app, "Hi"))

        self.assertEqual(self.captions(app.main).count("the order history ends at tick 1"), 2)
        self.assertIn("No tick can be worked.", self.captions(app.main))
        self.assertEqual((app.main.markdown[-1].value, self.tile(app, "Tick")), ("Hello.", "1"))

    def test_a_config_that_cannot_be_used_is_a_message(self):
        Path("bad.toml").write_text('name = "bad"\n')  # in the test's own folder
        app = self.run_app(config="bad.toml")
        self.assertIn("The plant can't start", app.error[0].value)

    def test_on_the_large_plant_the_tables_and_the_chat_are_cut(self):
        self.enterContext(patch.object(sidebar, "TABLE_ROWS", 2))
        self.enterContext(patch.object(chat, "CHAT_ENTRIES", 1))
        # After ten ticks there are more than two of each to cut.
        app = self.run_app(config=CONFIGS / "large.toml")

        self.rest(self.autopilot(app, 10))
        self.step(app)
        longest = max(self.loop.plant.snapshot().machines, key=lambda machine: len(machine.queue))
        app.sidebar.selectbox[0].set_value(longest.name)
        self.draw(app)

        orders, queue = (table.value for table in app.sidebar.dataframe)
        self.assertEqual((len(orders), len(queue)), (2, 2))
        self.assertEqual(orders["Loses"].tolist(), sorted(orders["Loses"], reverse=True))
        self.assertRegex(
            self.captions(app.sidebar),
            r"And 18 more machines\. \| And \d+ more orders?\. \| And \d+ more jobs?\.",
        )
        self.assertIn("1 earlier item not shown.", self.captions(app.main))
        self.assertEqual(self.names(app), ["step"])


class TestSessionHistory(InTemporaryFolder):
    def run_ticks(self, seed, history, ticks=30):
        plant = EmulatedPlant(SMALL, seed, history)
        for _ in range(ticks):
            planner_tick(plant, PLANNER, PlannerSettings.default(SMALL))
            plant.tick()

    def test_a_sessions_metrics_count_no_order_an_earlier_session_left_in_the_file(self):
        self.run_ticks(1, SessionHistory(DB_PATH), ticks=40)
        history = SessionHistory(DB_PATH)
        self.run_ticks(2, history)
        self.run_ticks(2, History("alone.db"))

        alone = compute("alone.db")
        self.assertEqual(compute(history.own_path), alone)
        # What the shared file would give: the earlier session's orders are still in it.
        self.assertGreater(compute(DB_PATH, until_tick=29).orders_placed, alone.orders_placed)

        folder = Path(history.own_path).parent
        del history
        self.assertFalse(folder.exists())


class TestText(unittest.TestCase):
    def test_a_reply_is_not_misread_as_markdown(self):
        shown = md("From ~$9 to <$5\nin `F1 $2`")
        self.assertEqual(shown, "From \\~\\$9 to \\<\\$5  \nin `F1 $2`")

    def test_stock_covers_that_differ_are_a_range_and_a_plant_without_any_shows_none(self):
        shown = [stock_cover(PlannerSettings(covers)) for covers in ({"F1": 18, "F2": 6}, {})]
        self.assertEqual(shown, ["Stock cover: 6 to 18 ticks.", None])


if __name__ == "__main__":
    unittest.main()
