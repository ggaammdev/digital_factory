"""Offline tests for the operator: Claude in the chat of a control loop, on the small plant. The
scripted model of test_agent stands in for Claude, and the real model class talks to a mocked API
where the size of a request is measured."""

import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage

from digital_factory.agent.claude import make_claude
from digital_factory.agent.conversation import REFUSAL_TEXT
from digital_factory.agent.operator import FROM_APP, Operator
from digital_factory.decision_log import DecisionLog
from digital_factory.evaluation.metrics import compute
from digital_factory.evaluation.records import tick_records
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import History
from digital_factory.policies.base import PlannerSettings
from digital_factory.policies.loop import ControlLoop
from digital_factory.policies.registry import make_planner
from tests.test_agent import (
    CLAUDE,
    CONFIGS,
    OVERLOADED,
    SMALL,
    TEXT,
    MockClaudeAPI,
    ScriptedChatModel,
    tool_calls,
)


class OperatorTest(unittest.TestCase):
    def setUp(self):
        """A planner that decides the queues again every tick has planned tick 0."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = str(Path(folder.name) / "plant.db")
        self.decisions = DecisionLog(self.path)
        self.loop = ControlLoop(
            EmulatedPlant(SMALL, seed=0, history=History(self.path)),
            make_planner("hand_set", SMALL),
            PlannerSettings.default(SMALL),
            self.decisions,
        )

    def make_operator(self, *replies):
        self.llm = ScriptedChatModel(replies=list(replies))
        return Operator(self.loop, self.decisions, self.llm)

    def state(self):
        """All that a change or a tick would alter."""
        loop = self.loop
        return loop.plant.snapshot(), loop.settings, loop.plan, loop.remaining

    def waiting(self):
        """The ids of the jobs that wait, the last of a queue first."""
        return [job.id for job in self.loop.plant.snapshot().jobs if job.state == "queued"][::-1]

    def rows(self):
        """Claude's rows in the decision log, by tick."""
        return {row["tick"]: row for row in self.decisions.read() if row["who"] == CLAUDE}

    def asked(self, call=-1):
        """The last message in one of the requests Claude was sent."""
        return self.llm.calls[call][-1].text

    def test_a_question_leaves_the_tick_and_the_schedule_as_they_were(self):
        operator = self.make_operator(
            tool_calls(("get_overview", {}), ("explain_job", {"job": self.waiting()[0]})),
            AIMessage("All on time."),
        )
        before = self.state()

        events = list(operator.stream_message("How is it going?"))

        self.assertEqual(self.state(), before)
        steps = ["tool_call"] * 2 + ["tool_result"] * 2
        self.assertEqual([event.kind for event in events if event.kind != "text"], steps)
        self.assertEqual(
            self.asked(0),
            f"{FROM_APP} The plant is at tick 0. The autopilot isn't running.\n\nHow is it going?",
        )
        (turn,) = operator.turns()
        self.assertEqual((turn.prompt, turn.events[-1].text), ("How is it going?", "All on time."))
        row = self.rows()[0]
        self.assertEqual((row["mode"], row["prompt"]), ("supervised", "How is it going?"))
        self.assertEqual((row["reads"], row["actions"]), (["get_overview", "explain_job"], []))
        self.assertEqual(row["note"], "All on time.")

    def test_the_messages_of_a_tick_share_a_row_and_the_next_tick_starts_another(self):
        first, second = self.waiting()[:2]
        operator = self.make_operator(
            tool_calls(("hold_job", {"job": first})), AIMessage("Held it."),
            tool_calls(("hold_job", {"job": second})), AIMessage("Held that too."),
            AIMessage("Two."),
        )  # fmt: skip

        self.assertEqual(operator.send_message(f"Hold {first}"), "Held it.")
        operator.send_message(f"And {second}")
        self.assertIn("The plant is still at tick 0.", self.asked(2))
        self.loop.step()
        self.loop.step()
        operator.send_message("How many are held?")
        self.assertIn("at tick 2, 2 ticks on from the person's last message.", self.asked())

        shared, last = self.rows()[0], self.rows()[2]
        self.assertEqual(shared["prompt"], f"(1) Hold {first}\n(2) And {second}")
        self.assertEqual(shared["note"], "(1) Held it.\n(2) Held that too.")
        self.assertEqual([a["args"]["job"] for a in shared["actions"]], [first, second])
        self.assertEqual(shared["state"]["totals"]["jobs_held"], 0)  # as the first message found it
        self.assertEqual((last["prompt"], last["actions"]), ("How many are held?", []))
        # What reads a stored run reads these rows too.
        self.assertEqual(compute(self.path).claude_changes["hold_job"], 2)
        self.assertEqual([len(r["changes"]) for r in tick_records(self.path)], [2, 0, 0])

    def test_a_turn_that_fails_leaves_its_lock_and_the_conversation_goes_on(self):
        job = self.waiting()[0]
        machine = next(j.machine for j in self.loop.plant.snapshot().jobs if j.id == job)
        operator = self.make_operator(
            tool_calls(("move_job", {"job": job, "machine": machine, "position": 0})),
            OVERLOADED,
            AIMessage("", response_metadata={"stop_reason": "refusal"}),
            AIMessage(f"{job} is locked."),
        )

        with self.assertLogs("digital_factory.agent", "ERROR"):
            *_, error = operator.stream_message(f"Make {job} next")
        self.assertEqual((error.kind, error.text), ("error", "overloaded"))
        self.assertEqual([lock.job for lock in self.loop.settings.locks], [job])
        row = self.rows()[0]
        self.assertEqual(row["note"], "The turn failed: overloaded")
        self.assertEqual([a["kind"] for a in row["actions"]], ["move_job"])
        self.assertEqual(row["settings"]["locks"], [{"job": job, "machine": machine, "ahead": 0}])

        self.assertEqual(operator.send_message("Well?"), REFUSAL_TEXT)
        self.assertEqual(operator.send_message("Did it work?"), f"{job} is locked.")

        self.assertIn("Your last turn failed and the person saw an error", self.asked())
        self.assertIn("tool", {message.type for message in self.llm.calls[-1]})  # its call's result
        note = f"(1) The turn failed: overloaded\n(2) The turn failed: {REFUSAL_TEXT}\n(3) {job} is"
        self.assertTrue(self.rows()[0]["note"].startswith(note))

    def test_running_ticks_is_left_to_the_loop(self):
        operator = self.make_operator(
            tool_calls(("start_autopilot", {"ticks": 20})), AIMessage("They will run now."),
            AIMessage(""), AIMessage("Not yet."),
        )  # fmt: skip
        plant, settings, plan, _ = self.state()

        operator.send_message("Run 20 ticks")

        self.assertEqual(self.state(), (plant, settings, plan, 20))
        operator.send_message("Done?")
        operator.send_message("Done?")  # the reply before was empty, which is no failure
        self.assertIn("The autopilot has 20 ticks left to run.\n\nDone?", self.asked())


class TestSize(unittest.TestCase):
    def test_on_the_large_plant_the_instruction_and_the_tools_stay_under_16000_characters(self):
        config, api = load(CONFIGS / "large.toml"), MockClaudeAPI([[TEXT]])
        loop = ControlLoop(
            EmulatedPlant(config, seed=0),
            make_planner("family_batch", config),
            PlannerSettings.default(config),
        )
        llm = make_claude("claude-opus-5-5", api_key="mock-key", http_client=api.client())
        Operator(loop, llm=llm).send_message("Hello")

        body = api.requests[0]["body"]

        self.assertEqual(len(body["tools"]), 15)
        instruction = body["system"][0]["text"]
        self.assertLess(len(instruction) + len(json.dumps(body["tools"])), 16_000)
        self.assertIn(loop.plant.rules_text(), instruction)
        self.assertNotIn("{rules}", instruction)


if __name__ == "__main__":
    unittest.main()
