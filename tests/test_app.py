"""Tests for the Streamlit chat UI, run headless with Streamlit's AppTest.

Claude is replaced by the scripted chat model from test_agent, so these need no credentials or
network access, and what the page stores goes to a temporary folder.
"""

import os
import tempfile
import threading
import unittest
from contextlib import chdir
from functools import partial
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from digital_factory.agent import conversation
from digital_factory.evaluation.metrics import compute
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.policies.base import PlannerSettings, planner_tick
from digital_factory.ui import chat
from digital_factory.ui.session import CONFIG_VARIABLE, DB_PATH, SessionHistory
from tests.test_agent import CONFIGS, OVERLOADED, PLANNER, SMALL, ScriptedChatModel, tool_calls

# The launcher at the repository root, as `streamlit run app.py` starts it.
APP = str(Path(__file__).resolve().parents[1] / "app.py")
LOOK = tool_calls(("get_overview", {}))


class InTemporaryFolder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(chdir(folder.name))  # factory.db goes to the working directory
        self.enterContext(patch.dict(os.environ))
        os.environ.pop(CONFIG_VARIABLE, None)


class TestChatApp(InTemporaryFolder):
    def run_app(self, *replies, config="small"):
        """Start the page on a plant, with a scripted model that gives these replies in order."""
        os.environ[CONFIG_VARIABLE] = str(CONFIGS / f"{config}.toml")
        self.llm = ScriptedChatModel(replies=list(replies))
        # Replaces the real Claude: nothing here reaches the Anthropic API.
        self.enterContext(patch.object(conversation, "make_claude", lambda model: self.llm))
        app = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(app.exception, app.exception)
        return app

    def send(self, app, text):
        app.chat_input[0].set_value(text).run()
        self.assertFalse(app.exception, app.exception)

    def click(self, app, label):
        next(button for button in app.button if button.label == label).click().run()
        self.assertFalse(app.exception, app.exception)

    def autopilot(self, app, ticks):
        app.sidebar.number_input[0].set_value(ticks)
        self.click(app, "Start autopilot")

    def tile(self, app, label):
        return next(tile.value for tile in app.sidebar.metric if tile.label == label)

    def captions(self, block):
        return " | ".join(caption.value for caption in block.caption)

    def test_a_message_shows_the_reply_and_its_steps_and_moves_the_plant_on(self):
        app = self.run_app(
            tool_calls(
                ("get_overview", {}), ("hold_job", {"job": "J99"}), ("get_machine", {"m": 1})
            ),
            AIMessage("All fine: $5 to ~$9.\nGo on."),
        )
        self.assertEqual(self.tile(app, "Tick"), "0")

        self.send(app, "What needs attention?")

        self.assertEqual([m.name for m in app.chat_message], ["user", "assistant"])
        self.assertIn("All fine: \\$5 to \\~\\$9.  \nGo on.", [m.value for m in app.main.markdown])
        self.assertIn("Tick 0. Planner: Queued", self.captions(app.main))
        self.assertEqual(
            [(step.label, step.icon) for step in app.expander],
            [
                ("Read the overview", ":material/check:"),
                # The plant refused the change.
                ("No job 'J99' is queued, held or running\\.", ":material/error:"),
                ("Look at machine ? · failed", ":material/error:"),
            ],
        )
        self.assertEqual(self.tile(app, "Tick"), "1")
        self.assertFalse(app.chat_input[0].disabled)
        app.sidebar.selectbox[0].set_value("M04").run()  # a redraw changes nothing else
        self.assertEqual((self.tile(app, "Tick"), len(app.chat_message)), ("1", 2))

        self.click(app, "New session")
        self.assertEqual((self.tile(app, "Tick"), len(app.chat_message)), ("0", 0))

    def test_the_autopilots_ticks_stand_among_the_persons_turns_and_a_failed_one_says_so(self):
        app = self.run_app(
            AIMessage("Hello."), LOOK, AIMessage("Held J3."), OVERLOADED, AIMessage("I held J3.")
        )
        self.send(app, "Hi")
        self.autopilot(app, 2)
        self.assertIn("Finished 2 ticks", self.captions(app.sidebar))

        self.send(app, "What did you do?")

        tick = ["autopilot", "assistant"]
        self.assertEqual(
            [m.name for m in app.chat_message],
            ["user", "assistant", *tick, *tick, "fallback", "user", "assistant"],
        )
        (error,) = app.error
        self.assertEqual(error.value, "The turn failed: overloaded")
        captions = self.captions(app.main)
        self.assertIn("The planner's schedule stood.", captions)
        self.assertIn("Autopilot (2 of 2): review this tick's schedule. |", captions)
        self.assertEqual(self.tile(app, "Tick"), "4")
        # Claude is told of the ticks with the person's message, which is shown without that.
        self.assertIn("- Tick 1: Held J3.", self.llm.calls[-1][-1].text)
        self.assertIn("What did you do?", [m.value for m in app.main.markdown])

    def test_stop_lets_the_running_tick_finish_and_starts_no_other(self):
        app = self.run_app()
        # As after a click on Stop: the script run was cut short, the turn went on in its thread.
        turn = chat.ChatTurn("Autopilot (1 of 5)", autopilot=True)
        run = chat.TurnRun(turn, app.session_state["view"])
        run.done.set()
        app.session_state["run"] = run
        app.session_state["autopilot"] = chat.AutopilotRun(total=5, step=1, stop=True)

        app.run()

        self.assertIn("Stopped by you after 1 of 5 ticks", self.captions(app.sidebar))
        self.assertEqual([m.name for m in app.chat_message], ["autopilot", "assistant"])
        self.assertEqual(self.llm.calls, [])

    def test_a_failure_of_the_plant_stops_the_autopilot_and_the_page_goes_on(self):
        app = self.run_app(AIMessage("Fine."), AIMessage("Fine again."))

        def broken():
            raise RuntimeError("the feed is down")

        plant = app.session_state["agent"].tools.plant
        with patch.object(plant, "tick", broken), patch.object(threading, "excepthook"):
            self.autopilot(app, 3)

        failure = "the planner or the plant failed \\(RuntimeError: the feed is down\\)"
        self.assertEqual([e.value for e in app.error], [f"The turn failed: {failure}"])
        self.assertIn(f"Stopped in tick 1 of 3: {failure}", self.captions(app.sidebar))
        self.assertEqual(self.tile(app, "Tick"), "0")
        self.send(app, "Go on")
        self.assertEqual(self.tile(app, "Tick"), "1")

    def test_no_message_is_sent_when_the_plant_has_no_tick_left(self):
        app = self.run_app()
        plant = app.session_state["agent"].tools.plant

        with patch.object(plant, "check_run", side_effect=ValueError("The orders end here.")):
            self.send(app, "Go on")

        self.assertIn("Not sent: each message is a tick", app.warning[0].value)
        self.assertEqual((self.llm.calls, len(app.chat_message)), ([], 0))

    def test_a_config_that_cannot_be_used_is_a_message(self):
        path = Path("bad.toml")  # in the test's own folder
        path.write_text('name = "bad"\n')
        os.environ[CONFIG_VARIABLE] = str(path)
        app = AppTest.from_file(APP, default_timeout=30).run()

        self.assertFalse(app.exception, app.exception)
        self.assertIn("The plant can't start", app.error[0].value)

    def test_on_the_large_plant_the_tables_and_the_chat_are_cut(self):
        # Seed 0: after ten ticks there are more than two of each to cut.
        seeded = partial(chat.new_agent, seed=0)
        self.enterContext(patch.multiple(chat, TABLE_ROWS=2, CHAT_TURNS=2, new_agent=seeded))
        app = self.run_app(*[AIMessage("Fine.")] * 10, config="large")

        self.autopilot(app, 10)

        orders, queue = (table.value for table in app.sidebar.dataframe)
        self.assertEqual((len(orders), len(queue)), (2, 2))
        self.assertEqual(orders["Loses"].tolist(), sorted(orders["Loses"], reverse=True))
        self.assertRegex(
            self.captions(app.sidebar),
            r"And 18 more machines\. \| And \d+ more orders?\. \| And \d+ more jobs?\.",
        )
        self.assertIn("8 earlier turns not shown.", self.captions(app.main))
        self.assertEqual(len(app.chat_message), 2 * 2)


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
        shown = chat.md("From ~$9 to <$5\nin `F1 $2`")
        self.assertEqual(shown, "From \\~\\$9 to \\<\\$5  \nin `F1 $2`")


if __name__ == "__main__":
    unittest.main()
