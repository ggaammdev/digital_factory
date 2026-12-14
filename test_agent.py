"""Offline tests for the LangGraph agent loop.

Claude is replaced by a scripted chat model, so these run without credentials
or network access. They cover the graph wiring: tool calls reaching the
factory, tool results going back to the model, and per-session memory.
"""

import os
import tempfile
import unittest
from typing import Any, List

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from agent import FactoryAgent
from state_engine import FactoryState
from tools import AFMTools

SYSTEM = "You are the factory manager."


class ScriptedChatModel(BaseChatModel):
    """Returns pre-written replies in order and records what it was sent."""

    replies: List[AIMessage]
    calls: List[List[BaseMessage]] = Field(default_factory=list)
    bound_tool_names: List[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        self.bound_tool_names = [t.name for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


class TestFactoryAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = FactoryState(db_path=os.path.join(self.tmp.name, "factory.db"))

    def make_agent(self, replies):
        self.llm = ScriptedChatModel(replies=replies)
        return FactoryAgent(AFMTools(self.state), SYSTEM, llm=self.llm)

    def test_all_eight_tools_are_bound(self):
        self.make_agent([])
        self.assertEqual(
            self.llm.bound_tool_names,
            [
                "start_job",
                "cancel_job",
                "repair_machine",
                "change_shift",
                "get_status",
                "get_financials",
                "get_market_forecast",
                "log_issue",
            ],
        )

    def test_tool_call_changes_the_factory_and_result_returns_to_model(self):
        agent = self.make_agent(
            [
                tool_call("start_job", {"order_id": "ORDER_1", "qty": 4}),
                AIMessage(content="Started ORDER_1."),
            ]
        )

        reply = agent.send_message("Start a job for 4 units")

        self.assertEqual(reply, "Started ORDER_1.")
        self.assertEqual(self.state.cash_balance, 800.0)  # 1000 - 4 * $50
        self.assertEqual([j["id"] for j in self.state.active_jobs], ["ORDER_1"])
        # The second model call saw the tool's own result message.
        tool_result = self.llm.calls[1][-1]
        self.assertIsInstance(tool_result, ToolMessage)
        self.assertIn("Job ORDER_1 started. Cost: $200.", tool_result.content)

    def test_dict_tool_results_reach_the_model_as_json(self):
        agent = self.make_agent(
            [tool_call("get_financials", {}), AIMessage(content="Cash is $1000.")]
        )

        agent.send_message("How are the finances?")

        self.assertIn('"Cash Balance": 1000.0', self.llm.calls[1][-1].content)

    def test_change_shift_toggles(self):
        agent = self.make_agent(
            [tool_call("change_shift", {}), AIMessage(content="Night shift is on.")]
        )

        agent.send_message("Switch crews")

        self.assertEqual(self.state.current_shift, "NIGHT")

    def test_system_instruction_is_sent_on_every_model_call(self):
        agent = self.make_agent(
            [tool_call("get_status", {}), AIMessage(content="All good.")]
        )

        agent.send_message("Status?")

        for messages in self.llm.calls:
            self.assertIsInstance(messages[0], SystemMessage)
            self.assertEqual(messages[0].content, SYSTEM)
            self.assertEqual(sum(isinstance(m, SystemMessage) for m in messages), 1)

    def test_session_remembers_earlier_turns(self):
        agent = self.make_agent(
            [AIMessage(content="Noted."), AIMessage(content="ORDER_7.")]
        )

        agent.send_message("The priority order is ORDER_7", session_id="s1")
        agent.send_message("Which order is the priority?", session_id="s1")

        second_call = [m.content for m in self.llm.calls[1]]
        self.assertEqual(
            second_call,
            [
                SYSTEM,
                "The priority order is ORDER_7",
                "Noted.",
                "Which order is the priority?",
            ],
        )

    def test_sessions_and_users_are_isolated(self):
        agent = self.make_agent(
            [AIMessage(content="a"), AIMessage(content="b"), AIMessage(content="c")]
        )

        agent.send_message("first", user_id="u1", session_id="s1")
        agent.send_message("second", user_id="u1", session_id="s2")
        agent.send_message("third", user_id="u2", session_id="s1")

        self.assertEqual([m.content for m in self.llm.calls[1]], [SYSTEM, "second"])
        self.assertEqual([m.content for m in self.llm.calls[2]], [SYSTEM, "third"])

    def test_each_completed_turn_advances_the_clock_by_one_tick(self):
        agent = self.make_agent(
            [
                tool_call("get_status", {}),
                AIMessage(content="All good."),
                AIMessage(content="Still good."),
            ]
        )

        agent.send_message("Status?")
        # One tick for the turn, however many tool calls it took.
        self.assertEqual(self.state.factory_clock, 1)

        agent.send_message("And now?")
        self.assertEqual(self.state.factory_clock, 2)

    def test_job_completes_and_pays_out_five_turns_after_it_starts(self):
        replies = [
            tool_call("start_job", {"order_id": "ORDER_1", "qty": 4}),
            AIMessage(content="Started ORDER_1."),
        ]
        replies += [AIMessage(content="Waiting.") for _ in range(4)]
        agent = self.make_agent(replies)

        agent.send_message("Start a job for 4 units")
        for _ in range(3):
            agent.send_message("Continue")

        self.assertEqual(self.state.factory_clock, 4)
        self.assertEqual(len(self.state.active_jobs), 1)
        self.assertEqual(self.state.inventory, 0)
        self.assertEqual(self.state.cash_balance, 800.0)

        agent.send_message("Continue")

        self.assertEqual(self.state.factory_clock, 5)
        self.assertEqual(self.state.active_jobs, [])
        self.assertEqual(self.state.inventory, 4)
        # 4 units sold at the market price, which stays within $125-$175.
        self.assertGreaterEqual(self.state.cash_balance, 800.0 + 4 * 125)
        self.assertLessEqual(self.state.cash_balance, 800.0 + 4 * 175)

    def test_failed_turn_does_not_advance_the_clock(self):
        agent = self.make_agent([])  # no scripted reply -> the model call raises

        agent.send_message("hello")

        self.assertEqual(self.state.factory_clock, 0)

    def test_failing_tool_is_reported_to_the_model_and_session_survives(self):
        def broken():
            raise RuntimeError("sensor offline")

        self.state.repair_machine = broken
        agent = self.make_agent(
            [
                tool_call("repair_machine", {}),
                AIMessage(content="The repair failed."),
                AIMessage(content="Still here."),
            ]
        )

        reply = agent.send_message("Repair the machine")

        self.assertEqual(reply, "The repair failed.")
        tool_result = self.llm.calls[1][-1]
        self.assertEqual(tool_result.status, "error")
        self.assertIn("sensor offline", tool_result.content)
        # The same session keeps working after the failure.
        self.assertEqual(agent.send_message("Are you there?"), "Still here.")

    def test_invalid_tool_arguments_are_reported_to_the_model(self):
        agent = self.make_agent(
            [
                tool_call("start_job", {"order_id": "ORDER_1", "qty": "lots"}),
                AIMessage(content="I need a number."),
            ]
        )

        reply = agent.send_message("Start a job for lots of units")

        self.assertEqual(reply, "I need a number.")
        self.assertEqual(self.llm.calls[1][-1].status, "error")
        self.assertEqual(self.state.active_jobs, [])
        self.assertEqual(self.state.cash_balance, 1000.0)

    def test_model_errors_come_back_as_system_error_text(self):
        agent = self.make_agent([])  # no scripted reply -> the model call raises

        reply = agent.send_message("hello")

        self.assertTrue(reply.startswith("System Error:"), reply)

    def test_refusal_is_reported_plainly(self):
        agent = self.make_agent(
            [AIMessage(content="", response_metadata={"stop_reason": "refusal"})]
        )

        self.assertEqual(
            agent.send_message("hello"), "The model declined to answer this request."
        )


if __name__ == "__main__":
    unittest.main()
