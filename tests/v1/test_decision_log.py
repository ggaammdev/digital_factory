"""Tests for the decision log: what the agent's turns leave in it, and its file.

Claude is replaced by the scripted chat model from test_agent.
"""

import os
import tempfile
import unittest

from langchain_core.messages import AIMessage

from digital_factory.v1.agent.control import FactoryAgent, autopilot_message_id, autopilot_prompt
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.decision_log import DecisionLog, DecisionRecord
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.history import SCHEMA_VERSION, History, schema_version
from tests.v1.test_agent import SYSTEM, ScriptedChatModel, tool_call


class TestAgentDecisions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "factory.db")

    def make_agent(self, replies, plant=None):
        self.plant = plant or EmulatedPlant(seed=1, history=History(self.path))
        self.log = DecisionLog(self.path)
        self.llm = ScriptedChatModel(replies=replies)
        return FactoryAgent(PlantTools(self.plant), SYSTEM, llm=self.llm, decisions=self.log)

    def test_a_persons_turn_that_starts_a_job_leaves_one_row(self):
        agent = self.make_agent(
            [
                tool_call("get_market_forecast", {}),
                tool_call("start_job", {"order_id": "ORDER_1", "qty": 4}, "call_2"),
                AIMessage(content="Started ORDER_1."),
            ]
        )

        agent.send_message("Start a job for 4 units")
        agent.send_message("hello")  # no scripted reply: the turn fails and records nothing

        (row,) = self.log.read()
        self.assertEqual(
            (row["tick"], row["who"], row["mode"]), (0, "agent:ScriptedChatModel", "supervised")
        )
        self.assertEqual(
            (row["prompt"], row["note"]), ("Start a job for 4 units", "Started ORDER_1.")
        )
        self.assertEqual(
            row["actions"],
            [
                {
                    "kind": "start_job",
                    "args": {"order_id": "ORDER_1", "qty": 4},
                    "ok": True,
                    "message": "Job ORDER_1 started. Cost: $200. Est. Duration: 5 ticks.",
                    "applied": True,
                }
            ],
        )
        self.assertEqual(row["reads"], ["get_market_forecast"])
        self.assertEqual(row["forecast"], PlantTools(EmulatedPlant(seed=1)).get_market_forecast())
        # The state seen when the turn began, before the job was paid for.
        self.assertEqual((row["snapshot"]["tick"], row["snapshot"]["cash"]), (0, 5000))
        self.assertEqual(self.plant.factory_clock, 1)

    def test_an_autopilot_turn_is_closed_loop_with_the_standing_message(self):
        agent = self.make_agent([AIMessage(content="Waiting.")])
        prompt = autopilot_prompt(1, 3)

        list(agent.stream_message(prompt, message_id=autopilot_message_id()))

        (row,) = self.log.read()
        self.assertEqual(
            (row["mode"], row["prompt"], row["note"]), ("closed-loop", prompt, "Waiting.")
        )
        self.assertEqual((row["reads"], row["forecast"], row["actions"]), ([], None, []))

    def test_a_failed_turns_actions_go_into_the_next_decision(self):
        job = {"order_id": "ORDER_1", "qty": 4}
        # The script runs out after the tool call, so the turn fails with the job started.
        agent = self.make_agent([tool_call("start_job", job)])
        agent.send_message("Start a job for 4 units")
        self.assertEqual(self.log.read(), [])

        self.llm.replies.append(AIMessage(content="Carried on."))
        agent.send_message("Carry on")

        (row,) = self.log.read()
        self.assertEqual((row["prompt"], row["note"]), ("Carry on", "Carried on."))
        self.assertEqual([(a["kind"], a["args"]) for a in row["actions"]], [("start_job", job)])
        self.assertEqual(row["snapshot"]["cash"], 5000)  # as the failed turn found it

    def test_an_unfinished_turn_can_be_recorded(self):
        agent = self.make_agent([tool_call("start_job", {"order_id": "ORDER_1", "qty": 4})])
        prompt = autopilot_prompt(1, 3)
        list(agent.stream_message(prompt, message_id=autopilot_message_id()))

        agent.record_unfinished_turn("The turn failed: no reply.")
        agent.record_unfinished_turn("Recorded once.")  # no turn is open now

        (row,) = self.log.read()
        self.assertEqual(
            (row["mode"], row["prompt"], row["note"]),
            ("closed-loop", prompt, "The turn failed: no reply."),
        )
        self.assertEqual([(a["kind"], a["applied"]) for a in row["actions"]], [("start_job", True)])
        self.assertEqual(self.plant.factory_clock, 0)

    def test_in_shadow_mode_actions_are_recorded_as_not_applied(self):
        plant = EmulatedPlant(seed=1)
        plant.applies_actions = False  # stands in for a plant that doesn't apply actions
        agent = self.make_agent([tool_call("repair_machine", {}), AIMessage("Repaired.")], plant)

        agent.send_message("Repair the machine")

        (row,) = self.log.read()
        self.assertEqual(row["mode"], "shadow")
        self.assertEqual([(a["ok"], a["applied"]) for a in row["actions"]], [(True, False)])


class TestDecisionLogFile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.path = os.path.join(tmp.name, "factory.db")
        self.snapshot = EmulatedPlant(seed=1).snapshot()

    def decision(self, who, note):
        return DecisionRecord(who=who, mode="closed-loop", snapshot=self.snapshot, note=note)

    def assert_one_file_with_both(self, log, history):
        self.assertEqual(os.listdir(self.dir), ["factory.db"])  # nothing renamed to a backup
        self.assertEqual(schema_version(self.path), SCHEMA_VERSION)
        self.assertEqual([row["note"] for row in log.read()], ["Idle."])
        self.assertEqual(history.run_info()["seed"], "3")

    def test_the_decision_log_can_open_the_file_before_the_history(self):
        log = DecisionLog(self.path)
        log.record(self.decision("rule:idle", "Idle."))

        history = History(self.path)
        EmulatedPlant(seed=3, history=history).tick()

        self.assert_one_file_with_both(log, history)

    def test_the_history_can_open_the_file_before_the_decision_log(self):
        History(self.path)
        log = DecisionLog(self.path)
        log.record(self.decision("rule:idle", "Idle."))

        history = History(self.path)  # a new session on the same file
        EmulatedPlant(seed=3, history=history).tick()

        self.assert_one_file_with_both(log, history)

    def test_a_later_run_replaces_a_decision_with_the_same_tick_and_decider(self):
        log = DecisionLog(self.path)
        log.record(self.decision("rule:idle", "First run."))
        log.record(self.decision("agent:m", "Another decider, same tick."))

        DecisionLog(self.path).record(self.decision("rule:idle", "Second run."))

        self.assertEqual(
            [(row["who"], row["note"]) for row in log.read()],
            [("agent:m", "Another decider, same tick."), ("rule:idle", "Second run.")],
        )


if __name__ == "__main__":
    unittest.main()
