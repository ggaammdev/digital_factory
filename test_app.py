"""Tests for the Streamlit chat UI, run headless with Streamlit's AppTest.

Claude is replaced by the scripted chat model from test_agent, so these need no
credentials or network access.
"""

import os
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import agent
from test_agent import SUMMARY, MockClaudeAPI, ScriptedChatModel, tool_call

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")


def app_module_note() -> str:
    """The app's compaction note, read from app.py without running the page."""
    import ast

    tree = ast.parse(open(APP).read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "COMPACTION_NOTE":
            return ast.literal_eval(node.value)
    raise AssertionError("COMPACTION_NOTE not found in app.py")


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
        patcher = patch("agent.make_claude", lambda model, **kwargs: self.llm)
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
            [b.label for b in app.button if b.label != "New session"],
            ["What's the factory status?", "Start a job for 5 units", "Decide the next job"],
        )
        self.assertEqual(self.metric(app, "Tick"), "0")
        self.assertEqual(self.metric(app, "Cash"), "$1,000")
        self.assertIn("Running normally", self.html(app))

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
        self.assertEqual(self.metric(app, "Cash"), "$800")
        jobs = app.sidebar.dataframe[0].value
        self.assertEqual(jobs["Order"].tolist(), ["ORDER_1"])
        self.assertEqual(jobs["Ticks left"].tolist(), [4])
        # The chat box is enabled again once the turn is over.
        self.assertFalse(app.chat_input[0].disabled)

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
        factory = app.session_state["factory"]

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

        notes = [c.value for c in app.caption if c.value == app_module_note()]
        self.assertEqual(len(notes), 1)
        self.assertIn("Picking up where we left off.", [m.value for m in app.markdown])

        self.send(app, "And now?")  # redrawn from the stored history
        self.assertEqual(len([c for c in app.caption if c.value == app_module_note()]), 1)
        self.assertEqual(api.requests[1]["body"]["messages"][1]["content"][0], SUMMARY)

    def test_new_session_resets_the_factory_and_chat(self):
        app = self.run_app([AIMessage(content="Noted.")])
        self.send(app, "hello")
        self.assertEqual(self.metric(app, "Tick"), "1")

        next(b for b in app.button if b.label == "New session").click().run()

        self.assertEqual(self.metric(app, "Tick"), "0")
        self.assertEqual(len(app.chat_message), 0)


if __name__ == "__main__":
    unittest.main()
