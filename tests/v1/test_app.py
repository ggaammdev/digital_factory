"""Tests for the Streamlit chat UI, run headless with Streamlit's AppTest.

Claude is replaced by the scripted chat model from test_agent, so these need no
credentials or network access.
"""

import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from digital_factory.v1.agent import control as agent
from digital_factory.v1.agent.autopilot import ClosedLoop
from digital_factory.v1.decision_log import DecisionLog
from digital_factory.v1.plant.config import DEFAULT_CONFIG_PATH
from digital_factory.v1.ui.chat import COMPACTION_NOTE
from tests.v1.test_agent import SUMMARY, MockClaudeAPI, ScriptedChatModel, tool_call
from tests.v1.test_machines import write_two_machines

# The launcher at the repository root, as `streamlit run app.py` starts it.
APP = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "app.py"
)


class TestChatApp(unittest.TestCase):
    def setUp(self):
        # The app writes factory.db to the working directory: keep it out of the project.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cwd = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, cwd)

    def run_app(self, replies, llm=None):
        """Start the app with a scripted model that gives these replies in order."""
        self.llm = llm or ScriptedChatModel(replies=replies)
        # Replaces the real Claude: nothing here reaches the Anthropic API.
        patcher = patch.object(agent, "make_claude", lambda model, **kwargs: self.llm)
        patcher.start()
        self.addCleanup(patcher.stop)
        app = AppTest.from_file(APP, default_timeout=30)
        app.run()
        self.assertFalse(app.exception, app.exception)
        return app

    def send(self, app, text):
        app.chat_input[0].set_value(text).run()
        self.assertFalse(app.exception, app.exception)

    def metric(self, app, label):
        return next(m.value for m in app.sidebar.metric if m.label == label)

    def html(self, app):
        return " ".join(el.proto.body for el in app.sidebar.get("html"))

    def test_first_load_shows_the_welcome_and_a_fresh_factory(self):
        app = self.run_app([])

        self.assertEqual(
            [b.label for b in app.main.button],
            ["What's the factory status?", "Start a job for 5 units", "Decide the next job"],
        )
        self.assertEqual(self.metric(app, "Tick"), "0")
        self.assertEqual(self.metric(app, "Cash"), "$5,000")
        self.assertIn("Running normally", self.html(app))

    def test_the_plant_config_file_comes_from_the_environment(self):
        config = DEFAULT_CONFIG_PATH.read_text()
        with open("plant.toml", "w") as f:
            f.write(config.replace("starting_cash = 5000.0", "starting_cash = 7000.0"))

        with patch.dict(os.environ, {"DIGITAL_FACTORY_CONFIG": "plant.toml"}):
            app = self.run_app([])

        self.assertEqual(self.metric(app, "Cash"), "$7,000")

    def test_a_plant_with_several_machines_and_products_shows_each_in_the_sidebar(self):
        with patch.dict(os.environ, {"DIGITAL_FACTORY_CONFIG": str(write_two_machines("."))}):
            app = self.run_app(
                [
                    tool_call(
                        "start_job", {"order_id": "J1", "qty": 4, "product": "B", "machine": "M1"}
                    ),
                    AIMessage(content="Started J1."),
                ]
            )

        self.send(app, "Start 4 B on M1")

        self.assertIn("Start job J1 · 4 units of B on M1", [s.label for s in app.get("status")])
        html = self.html(app)
        self.assertIn("M1 health", html)
        self.assertIn("M2 health", html)
        captions = [c.value for c in app.sidebar.caption]
        self.assertIn("Stock: 0 A, 0 B", captions)
        self.assertIn("M1: 4 of 10 units in production.", captions)
        self.assertIn("M2: 0 of 6 units in production.", captions)
        jobs = app.sidebar.dataframe[0].value
        self.assertEqual((jobs["Product"].tolist(), jobs["Machine"].tolist()), (["B"], ["M1"]))

    def test_a_turn_shows_reply_and_tool_step_and_updates_the_sidebar(self):
        app = self.run_app(
            [
                tool_call("start_job", {"order_id": "ORDER_1", "qty": 4}),
                AIMessage(content="Started ORDER_1 for $200."),
            ]
        )

        self.send(app, "Start a job for 4 units")

        self.assertEqual([m.name for m in app.chat_message], ["user", "assistant"])
        self.assertIn("Started ORDER_1 for \\$200.", [m.value for m in app.markdown])
        steps = [s.label for s in app.get("status")]
        self.assertEqual(steps, ["Start job ORDER\\_1 · 4 units"])
        self.assertEqual(self.metric(app, "Tick"), "1")
        self.assertEqual(
            self.metric(app, "Cash"), "$4,500"
        )  # $200 of materials, $300 running costs
        jobs = app.sidebar.dataframe[0].value
        self.assertEqual(jobs["Order"].tolist(), ["ORDER_1"])
        self.assertEqual(jobs["Ticks left"].tolist(), [4])
        captions = [c.value for c in app.sidebar.caption]
        self.assertIn("4 of 30 units in production.", captions)
        last_tick = next(c for c in captions if c.startswith("Last tick"))
        self.assertRegex(
            last_tick,
            r"^Last tick: sold 0 of \d+ units wanted at \\\$[\d.]+, for \\\$0\. Costs \\\$300\.$",
        )
        # The chat box is enabled again once the turn is over.
        self.assertFalse(app.chat_input[0].disabled)
        # The turn is in the decision log, next to the plant's history.
        (decision,) = DecisionLog("factory.db").read()
        self.assertEqual(
            (decision["mode"], decision["prompt"]), ("supervised", "Start a job for 4 units")
        )

    def test_suggestion_button_sends_its_text(self):
        app = self.run_app([AIMessage(content="All good.")])

        next(b for b in app.button if b.label == "What's the factory status?").click().run()

        self.assertEqual(self.llm.calls[0][-1].content, "What's the factory status?")
        self.assertIn("All good.", [m.value for m in app.markdown])

    def test_failed_turn_shows_an_error_that_stays_in_the_chat(self):
        app = self.run_app([])  # no scripted reply -> the model call raises

        self.send(app, "hello")

        self.assertEqual(len(app.error), 1)
        self.assertIn("The turn failed", app.error[0].value)
        self.assertEqual(self.metric(app, "Tick"), "0")

        self.llm.replies.append(AIMessage(content="Back again."))
        self.send(app, "hello again")
        self.assertEqual(len(app.error), 1)  # the earlier error is still shown
        self.assertIn("Back again.", [m.value for m in app.markdown])

    def test_health_meter_shows_warning_and_critical_states(self):
        app = self.run_app([])
        factory = app.session_state["plant"]

        factory.machine_health = 40.0
        app.run()
        self.assertIn("Wearing down: plan a repair", self.html(app))

        factory.machine_health = 0.0
        app.run()
        self.assertIn("Broken: repair before starting jobs", self.html(app))

    def test_compaction_shows_a_note_that_stays_in_the_chat(self):
        # The real Claude model class against a mocked API, streaming as the UI does.
        api = MockClaudeAPI(
            [
                [SUMMARY, {"type": "text", "text": "Picking up where we left off."}],
                [{"type": "text", "text": "Done."}],
            ]
        )
        app = self.run_app(
            [], llm=agent.make_claude(agent.DEFAULT_MODEL, api_key="mock", http_client=api.client())
        )

        self.send(app, "Continue")

        notes = [c.value for c in app.caption if c.value == COMPACTION_NOTE]
        self.assertEqual(len(notes), 1)
        self.assertIn("Picking up where we left off.", [m.value for m in app.markdown])

        self.send(app, "And now?")  # redrawn from the stored history
        self.assertEqual(len([c for c in app.caption if c.value == COMPACTION_NOTE]), 1)
        self.assertEqual(api.requests[1]["body"]["messages"][1]["content"][0], SUMMARY)

    def start_autopilot(self, app, ticks):
        app.sidebar.number_input[0].set_value(ticks)
        self.button(app, "Start autopilot").click().run()
        self.assertFalse(app.exception, app.exception)

    def button(self, app, label):
        return next(b for b in app.button if b.label == label)

    def autopilot_note(self, app):
        """The caption under the autopilot's Start button."""
        captions = [c.value for c in app.sidebar.caption]
        return next(c for c in captions if "tick" in c)

    def test_autopilot_runs_one_turn_per_tick_and_then_stops(self):
        app = self.run_app(
            [
                tool_call("start_job", {"order_id": "AUTO_1", "qty": 4}),
                AIMessage(content="Started AUTO_1: prices peak in five ticks."),
                AIMessage(content="Waiting for AUTO_1 to finish."),
                AIMessage(content="Still waiting."),
            ]
        )

        self.start_autopilot(app, 3)

        prompts = [call[-1].content for call in self.llm.calls if call[-1].type == "human"]
        self.assertEqual(
            prompts,
            [
                "Autopilot (1 of 3): manage the factory for this tick.",
                "Autopilot (2 of 3): manage the factory for this tick.",
                "Autopilot (3 of 3): manage the factory for this tick.",
            ],
        )
        self.assertEqual([m.name for m in app.chat_message], ["autopilot", "assistant"] * 3)
        self.assertEqual(self.metric(app, "Tick"), "3")
        self.assertEqual(
            self.metric(app, "Cash"), "$3,900"
        )  # $200 of materials, 3 ticks of running costs
        self.assertEqual(self.autopilot_note(app), "Finished all 3 ticks.")
        # Everything is enabled again once the run is over.
        self.assertFalse(app.chat_input[0].disabled)
        self.assertFalse(self.button(app, "Start autopilot").disabled)
        self.assertFalse(self.button(app, "New session").disabled)

    def test_autopilot_falls_back_to_the_rule_and_stops_after_three_failures(self):
        app = self.run_app([AIMessage(content="Nothing to do yet.")])  # ticks 2 on have no reply

        self.start_autopilot(app, 5)

        self.assertEqual(len(self.llm.calls), 4)  # ticks 2 to 4 failed, and no tick 5 was started
        self.assertEqual(
            self.autopilot_note(app),
            "Stopped after 4 of 5 ticks: the agent failed 3 ticks in a row.",
        )
        self.assertEqual(
            [m.name for m in app.chat_message],
            ["autopilot", "assistant"] + ["autopilot", "assistant", "fallback"] * 3,
        )
        self.assertEqual(len(app.error), 3)
        captions = [c.value for c in app.main.caption]
        fallback = [c for c in captions if c.startswith("The turn failed, so the fallback rule")]
        self.assertEqual(len(fallback), 3)
        self.assertIn("rule match_forecast ran this tick: Tick ", fallback[0])
        # The autopilot's message after fallback ticks says so.
        self.assertIn(
            "The fallback rule ran the last 1 tick because your turn failed. "
            + agent.autopilot_prompt(3, 5),
            captions,
        )
        self.assertTrue(
            self.llm.calls[3][-1].content.startswith("The fallback rule ran the last 2 ticks")
        )
        self.assertEqual(self.metric(app, "Tick"), "4")  # the rule ran ticks 2 to 4

    def test_autopilot_stops_when_the_factory_cannot_do_anything(self):
        app = self.run_app([AIMessage(content="Too little cash to start a job.")] * 3)
        app.session_state["plant"].cash_balance = 30.0

        self.start_autopilot(app, 3)

        self.assertEqual(len(self.llm.calls), 1)
        self.assertEqual(
            self.autopilot_note(app),
            "Stopped after 1 of 3 ticks: there isn't enough cash to start another job.",
        )

    def test_stop_lets_the_running_tick_finish_and_starts_no_other(self):
        # A tick that was running when Stop was clicked: Streamlit cut the
        # script run short, but the turn went on in its worker thread.
        app = self.run_app([AIMessage(content="Started nothing this tick.")])
        factory_agent = app.session_state["agent"]
        message_id = agent.autopilot_message_id()
        prompt = agent.autopilot_prompt(1, 5)
        events = list(
            factory_agent.stream_message(
                prompt, session_id=app.session_state["session_id"], message_id=message_id
            )
        )
        done = threading.Event()
        done.set()
        app.session_state["turn"] = SimpleNamespace(
            prompt=prompt,
            message_id=message_id,
            autopilot=True,
            turns_before=[],
            cash_before=1000.0,
            inventory_before=0,
            events=events,
            done=done,
        )
        loop = ClosedLoop(session_id=app.session_state["session_id"])
        app.session_state["autopilot"] = {"step": 1, "total": 5, "stop": True, "loop": loop}

        app.run()

        self.assertFalse(app.exception, app.exception)
        self.assertEqual(len(self.llm.calls), 1)
        self.assertEqual(self.autopilot_note(app), "Stopped by you after 1 of 5 ticks.")
        self.assertIn("Started nothing this tick.", [m.value for m in app.markdown])
        self.assertEqual(self.metric(app, "Tick"), "1")

    def seed(self, app):
        """The seed the sidebar shows in small print."""
        return next(c.value for c in app.sidebar.caption if c.value.startswith("Seed: "))

    def test_the_sidebar_shows_metrics_for_the_session_so_far(self):
        app = self.run_app(
            [
                tool_call("start_job", {"order_id": "ORDER_1", "qty": 6}),
                AIMessage(content="Started ORDER_1."),
            ]
        )
        tiles = ["Met demand", "Line utilization", "Throughput"]
        self.assertEqual([self.metric(app, tile) for tile in tiles], ["–", "–", "–"])  # no tick

        self.send(app, "Start a job for 6 units")

        # Tick 1: no stock to sell, 6 of the line's 30 units in production, none finished.
        self.assertEqual([self.metric(app, tile) for tile in tiles], ["0%", "20%", "0.0"])

        # The earlier session's tick 1 is still in factory.db, but it isn't this session's.
        self.button(app, "New session").click().run()
        self.assertEqual([self.metric(app, tile) for tile in tiles], ["–", "–", "–"])

    def test_new_session_resets_the_factory_and_chat(self):
        app = self.run_app([AIMessage(content="Noted.")])
        self.send(app, "hello")
        self.assertEqual(self.metric(app, "Tick"), "1")
        seed = self.seed(app)
        self.assertEqual(seed, f"Seed: {app.session_state.plant.seed}")

        next(b for b in app.button if b.label == "New session").click().run()

        self.assertEqual(self.metric(app, "Tick"), "0")
        self.assertEqual(len(app.chat_message), 0)
        self.assertNotEqual(self.seed(app), seed)  # a new session picks a new seed


if __name__ == "__main__":
    unittest.main()
