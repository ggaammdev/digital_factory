"""Offline tests for the LangGraph agent loop.

Claude is replaced by a scripted chat model, so these run without credentials
or network access. They cover the graph wiring: tool calls reaching the
factory, tool results going back to the model, and per-session memory.
"""

import json
import re
import time
import unittest
from itertools import pairwise
from typing import Any, List

import httpx2
from anthropic import DefaultHttpxClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from digital_factory.v1.agent.control import (
    COMPACTION_BETA,
    COMPACTION_TRIGGER_TOKENS,
    DEFAULT_MODEL,
    REFUSAL_TEXT,
    AgentEvent,
    FactoryAgent,
    autopilot_message_id,
    autopilot_prompt,
    is_autopilot,
    make_claude,
)
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.interface import MarketPoint

SYSTEM = "You are the factory manager."


class ScriptedChatModel(BaseChatModel):
    """Returns pre-written replies in order and records what it was sent."""

    replies: List[AIMessage]
    calls: List[List[BaseMessage]] = Field(default_factory=list)
    bound_tool_names: List[str] = Field(default_factory=list)
    # Pause between streamed words, to watch streaming in the UI.
    word_delay: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        self.bound_tool_names = [t.name for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        # Used instead of _generate when the reply is being streamed: the text
        # word by word, then the tool calls, as a real chat model sends them.
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        for word in re.findall(r"\S+\s*", reply.text):
            time.sleep(self.word_delay)
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=word))
            if run_manager:
                run_manager.on_llm_new_token(word, chunk=chunk)
            yield chunk
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                    for i, c in enumerate(reply.tool_calls)
                ],
                response_metadata=reply.response_metadata,
            )
        )


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


class TestFactoryAgent(unittest.TestCase):
    def setUp(self):
        self.state = EmulatedPlant()

    def make_agent(self, replies):
        self.llm = ScriptedChatModel(replies=replies)
        return FactoryAgent(PlantTools(self.state), SYSTEM, llm=self.llm)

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
        # 5000 - 4 units at $50, then the turn's tick: $300 running costs.
        self.assertEqual(self.state.cash_balance, 4500.0)
        self.assertEqual([j["id"] for j in self.state.active_jobs], ["ORDER_1"])
        # The second model call saw the tool's own result message.
        tool_result = self.llm.calls[1][-1]
        self.assertIsInstance(tool_result, ToolMessage)
        self.assertIn("Job ORDER_1 started. Cost: $200.", tool_result.content)

    def test_dict_tool_results_reach_the_model_as_json(self):
        agent = self.make_agent(
            [tool_call("get_financials", {}), AIMessage(content="Cash is $5000.")]
        )

        agent.send_message("How are the finances?")

        self.assertIn('"Cash Balance": 5000.0', self.llm.calls[1][-1].content)

    def test_change_shift_toggles(self):
        agent = self.make_agent(
            [tool_call("change_shift", {}), AIMessage(content="Night shift is on.")]
        )

        agent.send_message("Switch crews")

        self.assertEqual(self.state.current_shift, "NIGHT")

    def test_system_instruction_is_sent_on_every_model_call(self):
        agent = self.make_agent([tool_call("get_status", {}), AIMessage(content="All good.")])

        agent.send_message("Status?")

        for messages in self.llm.calls:
            self.assertIsInstance(messages[0], SystemMessage)
            self.assertEqual(messages[0].text, SYSTEM)
            self.assertEqual(sum(isinstance(m, SystemMessage) for m in messages), 1)

    def test_session_remembers_earlier_turns(self):
        agent = self.make_agent([AIMessage(content="Noted."), AIMessage(content="ORDER_7.")])

        agent.send_message("The priority order is ORDER_7", session_id="s1")
        agent.send_message("Which order is the priority?", session_id="s1")

        second_call = [m.text for m in self.llm.calls[1]]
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

        self.assertEqual([m.text for m in self.llm.calls[1]], [SYSTEM, "second"])
        self.assertEqual([m.text for m in self.llm.calls[2]], [SYSTEM, "third"])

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

    def test_job_finishes_five_turns_after_it_starts_and_its_units_sell(self):
        self.state._market = lambda product, tick: MarketPoint(3, 150.0)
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
        self.assertEqual(self.state.cash_balance, 5000.0 - 200 - 4 * 300)

        agent.send_message("Continue")

        # 4 units finished; the 3 buyers wanted at $150 took 3, and 1 waits in stock.
        self.assertEqual(self.state.factory_clock, 5)
        self.assertEqual(self.state.active_jobs, [])
        self.assertEqual(self.state.inventory, 1)
        self.assertEqual(self.state.cash_balance, 3600.0 + 3 * 150 - 300 - 2)

    def test_failed_turn_does_not_advance_the_clock(self):
        agent = self.make_agent([])  # no scripted reply -> the model call raises

        agent.send_message("hello")

        self.assertEqual(self.state.factory_clock, 0)

    def test_failing_tool_is_reported_to_the_model_and_session_survives(self):
        def broken(action):
            raise RuntimeError("sensor offline")

        self.state.apply = broken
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
        self.assertEqual(self.state.cash_balance, 5000.0 - 300)  # only the turn's running costs

    def test_model_errors_come_back_as_system_error_text(self):
        agent = self.make_agent([])  # no scripted reply -> the model call raises

        reply = agent.send_message("hello")

        self.assertTrue(reply.startswith("System Error:"), reply)

    def test_refusal_is_reported_plainly(self):
        agent = self.make_agent(
            [AIMessage(content="", response_metadata={"stop_reason": "refusal"})]
        )

        self.assertEqual(agent.send_message("hello"), REFUSAL_TEXT)

    def test_session_continues_after_a_failed_turn(self):
        agent = self.make_agent([])
        agent.send_message("hello")  # no scripted reply -> the model call raises
        self.llm.replies.append(AIMessage(content="Back again."))

        self.assertEqual(agent.send_message("hello again"), "Back again.")
        self.assertEqual(self.state.factory_clock, 1)


class TestStreamMessage(unittest.TestCase):
    def setUp(self):
        self.state = EmulatedPlant()

    def make_agent(self, replies):
        self.llm = ScriptedChatModel(replies=replies)
        return FactoryAgent(PlantTools(self.state), SYSTEM, llm=self.llm)

    def test_turn_streams_text_tool_call_and_result_in_order(self):
        first = tool_call("start_job", {"order_id": "ORDER_1", "qty": 2})
        first.content = "Starting it now."
        agent = self.make_agent([first, AIMessage(content="ORDER_1 is running.")])

        events = list(agent.stream_message("Start a job for 2 units"))

        kinds = [e.kind for e in events]
        self.assertEqual(kinds, ["text"] * 3 + ["tool_call", "tool_result"] + ["text"] * 3)
        self.assertEqual("".join(e.text for e in events[:3]), "Starting it now.")
        self.assertEqual("".join(e.text for e in events[5:]), "ORDER_1 is running.")
        call, result = events[3], events[4]
        self.assertEqual(call.tool_name, "start_job")
        self.assertEqual(call.tool_args, {"order_id": "ORDER_1", "qty": 2})
        self.assertEqual(result.tool_call_id, call.tool_call_id)
        self.assertEqual(result.tool_name, "start_job")
        self.assertIn("Job ORDER_1 started.", result.text)
        self.assertFalse(result.is_error)
        self.assertEqual(self.state.factory_clock, 1)

    def test_failing_tool_is_streamed_as_an_error_result(self):
        self.state.apply = lambda action: 1 / 0
        agent = self.make_agent([tool_call("repair_machine", {}), AIMessage(content="It failed.")])

        results = [e for e in agent.stream_message("Repair") if e.kind == "tool_result"]

        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].is_error)
        self.assertIn("ZeroDivisionError", results[0].text)

    def test_model_failure_ends_with_an_error_event_and_no_tick(self):
        agent = self.make_agent([])

        events = list(agent.stream_message("hello"))

        self.assertEqual([e.kind for e in events], ["error"])
        self.assertIn("pop from empty list", events[0].text)
        self.assertEqual(self.state.factory_clock, 0)

    def test_refusal_event(self):
        agent = self.make_agent(
            [AIMessage(content="", response_metadata={"stop_reason": "refusal"})]
        )

        events = list(agent.stream_message("hello"))

        self.assertEqual([e.kind for e in events], ["refusal"])
        self.assertEqual(events[0].text, REFUSAL_TEXT)
        self.assertEqual(self.state.factory_clock, 0)  # a refused turn ends like a failed one

    def test_history_holds_the_whole_turn_under_the_given_message_id(self):
        agent = self.make_agent([tool_call("get_status", {}), AIMessage(content="All good.")])

        list(agent.stream_message("Status?", session_id="s1", message_id="m1"))

        history = agent.history(session_id="s1")
        self.assertEqual(
            [type(m) for m in history],
            [HumanMessage, AIMessage, ToolMessage, AIMessage],
        )
        self.assertEqual(history[0].id, "m1")
        self.assertEqual(history[-1].text, "All good.")
        self.assertEqual(agent.history(session_id="other"), [])

    def test_turns_are_plain_records_of_the_session(self):
        agent = self.make_agent(
            [
                tool_call("start_job", {"order_id": "ORDER_1", "qty": 4}),
                AIMessage(content="Started ORDER_1."),
                AIMessage(content="Waiting."),
            ]
        )
        agent.send_message("Start a job for 4 units", session_id="s1")
        message_id = autopilot_message_id()
        list(agent.stream_message(autopilot_prompt(1, 1), session_id="s1", message_id=message_id))

        first, second = agent.turns(session_id="s1")

        self.assertEqual((first.prompt, first.autopilot), ("Start a job for 4 units", False))
        self.assertEqual(
            [(e.kind, e.tool_name, e.text) for e in first.events],
            [
                ("text", "", ""),  # the reply that only called a tool
                ("tool_call", "start_job", ""),
                (
                    "tool_result",
                    "start_job",
                    "Job ORDER_1 started. Cost: $200. Est. Duration: 5 ticks.",
                ),
                ("text", "", "Started ORDER_1."),
            ],
        )
        self.assertEqual(first.events[1].tool_args, {"order_id": "ORDER_1", "qty": 4})
        self.assertEqual((second.prompt, second.message_id), (autopilot_prompt(1, 1), message_id))
        self.assertTrue(second.autopilot)
        self.assertEqual([(e.kind, e.text) for e in second.events], [("text", "Waiting.")])
        self.assertEqual(agent.turns(session_id="other"), [])


class TestAutopilot(unittest.TestCase):
    def setUp(self):
        self.state = EmulatedPlant()
        self.agent = FactoryAgent(PlantTools(self.state), SYSTEM, llm=ScriptedChatModel(replies=[]))

    def test_prompt_names_the_tick_and_the_run_length(self):
        self.assertEqual(
            autopilot_prompt(3, 10), "Autopilot (3 of 10): manage the factory for this tick."
        )

    def test_autopilot_messages_are_told_apart_by_their_id(self):
        self.assertTrue(is_autopilot(HumanMessage("Autopilot", id=autopilot_message_id())))
        self.assertFalse(is_autopilot(HumanMessage("Autopilot (1 of 2): ...", id="m1")))
        self.assertFalse(is_autopilot(HumanMessage("hello")))
        self.assertFalse(is_autopilot(AIMessage("x", id=autopilot_message_id())))
        self.assertNotEqual(autopilot_message_id(), autopilot_message_id())

    def test_carries_on_after_an_ordinary_tick(self):
        text = AgentEvent("text", text="Waiting.")
        self.assertIsNone(self.agent.autopilot_stop_reason([text]))

    def test_stops_after_a_failed_or_refused_turn(self):
        self.assertEqual(
            self.agent.autopilot_stop_reason([AgentEvent("error", text="overloaded")]),
            "the turn failed",
        )
        self.assertEqual(
            self.agent.autopilot_stop_reason([AgentEvent("refusal", text=REFUSAL_TEXT)]),
            "Claude declined the request",
        )

    def test_stops_when_no_job_is_running_and_none_can_start(self):
        self.state.cash_balance = 30.0
        self.assertEqual(
            self.agent.autopilot_stop_reason([]), "there isn't enough cash to start another job"
        )

        self.state.cash_balance = 150.0
        self.state.machine_health = 0.5  # less than one unit's wear
        self.assertEqual(
            self.agent.autopilot_stop_reason([]),
            "the machine is worn out and there isn't enough cash to repair it",
        )

    def test_carries_on_while_a_job_can_still_pay_out_or_a_repair_is_affordable(self):
        self.state.cash_balance = 30.0
        self.state.active_jobs.append({"id": "J1", "qty": 1, "duration": 2, "cost": 50})
        self.assertIsNone(self.agent.autopilot_stop_reason([]))

        self.state.active_jobs.clear()
        self.state.inventory = 3  # stock still to sell
        self.assertIsNone(self.agent.autopilot_stop_reason([]))
        self.state.inventory = 0

        self.state.active_jobs.clear()
        self.state.cash_balance = 500.0
        self.state.machine_health = 0.0
        self.assertIsNone(self.agent.autopilot_stop_reason([]))


SUMMARY = {
    "type": "compaction",
    "content": "Earlier: ORDER_1 started.",
    "signature": "sig_c",
    "tool_changes": [],
}


class MockClaudeAPI:
    """A stand-in for the Anthropic Messages API, for the real Claude model class.

    Each reply is a list of content blocks. Streaming requests get them as
    server-sent events, shaped as the API sends them; others get plain JSON.
    Every request body and its headers are recorded. `usage` is what a reply
    reports as it starts, `delta_usage` what it reports at its end; a reply
    that isn't streamed reports both at once.
    """

    usage = {"input_tokens": 10, "output_tokens": 5}
    delta_usage = {"output_tokens": 5}

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def client(self):
        return DefaultHttpxClient(transport=httpx2.MockTransport(self.handle))

    def handle(self, request):
        body = json.loads(request.content)
        self.requests.append({"body": body, "headers": dict(request.headers)})
        content = self.replies.pop(0)
        stop = "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn"
        message = {
            "id": f"msg_{len(self.requests)}",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "stop_sequence": None,
            "usage": self.usage,
        }
        if not body.get("stream"):
            final = {**message, "usage": {**self.usage, **self.delta_usage}}
            return httpx2.Response(200, json={**final, "content": content, "stop_reason": stop})
        events = [
            {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}}
        ]
        for i, block in enumerate(content):
            if block["type"] == "text":
                events.append(
                    {
                        "type": "content_block_start",
                        "index": i,
                        "content_block": {"type": "text", "text": ""},
                    }
                )
                events.append(
                    {
                        "type": "content_block_delta",
                        "index": i,
                        "delta": {"type": "text_delta", "text": block["text"]},
                    }
                )
            elif block["type"] == "tool_use":
                events.append(
                    {
                        "type": "content_block_start",
                        "index": i,
                        "content_block": {**block, "input": {}},
                    }
                )
                events.append(
                    {
                        "type": "content_block_delta",
                        "index": i,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": json.dumps(block["input"]),
                        },
                    }
                )
            elif block["type"] == "compaction" and "signature" in block:
                # The whole block on the start event, no delta: what the API
                # sent for on-demand compaction in live checks.
                events.append({"type": "content_block_start", "index": i, "content_block": block})
            elif block["type"] == "compaction":
                # Only the type on the start event, the summary in a delta: what
                # it sent for threshold compaction on Claude Opus 5.5 and Haiku 5.5.
                events.append(
                    {
                        "type": "content_block_start",
                        "index": i,
                        "content_block": {"type": "compaction"},
                    }
                )
                events.append(
                    {
                        "type": "content_block_delta",
                        "index": i,
                        "delta": {
                            "type": "compaction_delta",
                            "content": block["content"],
                            "encrypted_content": None,
                        },
                    }
                )
            events.append({"type": "content_block_stop", "index": i})
        events.append(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop, "stop_sequence": None},
                "usage": self.delta_usage,
            }
        )
        events.append({"type": "message_stop"})
        sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})


class TestClaudeRequests(unittest.TestCase):
    """The real Claude model class, against a mocked API: what each request carries."""

    def setUp(self):
        self.state = EmulatedPlant()

    def make_agent(self, replies):
        self.api = MockClaudeAPI(replies)
        llm = make_claude(DEFAULT_MODEL, api_key="mock-key", http_client=self.api.client())
        return FactoryAgent(PlantTools(self.state), SYSTEM, llm=llm)

    def test_requests_turn_on_caching_and_compaction(self):
        agent = self.make_agent([[{"type": "text", "text": "Hi."}]])

        agent.send_message("hello")

        request = self.api.requests[0]
        body = request["body"]
        self.assertEqual(body["cache_control"], {"type": "ephemeral"})
        self.assertEqual(
            body["system"],
            [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        )
        self.assertEqual(
            body["context_management"],
            {
                "edits": [
                    {
                        "type": "compact_20260112",
                        "trigger": {"type": "input_tokens", "value": COMPACTION_TRIGGER_TOKENS},
                    }
                ]
            },
        )
        self.assertIn(COMPACTION_BETA, request["headers"]["anthropic-beta"])

    def test_each_request_repeats_the_previous_one_unchanged(self):
        # The cache only helps if every request starts with the previous one,
        # byte for byte. The same holds for streamed turns from the chat UI.
        agent = self.make_agent(
            [
                [
                    {"type": "text", "text": "Starting."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "start_job",
                        "input": {"order_id": "ORDER_1", "qty": 2},
                    },
                ],
                [{"type": "text", "text": "ORDER_1 is running."}],
                [{"type": "text", "text": "Still running."}],
            ]
        )

        list(agent.stream_message("Start a job for 2 units"))
        agent.send_message("How is it going?")

        bodies = [r["body"] for r in self.api.requests]
        for earlier, later in pairwise(bodies):
            self.assertEqual(later["system"], earlier["system"])
            self.assertEqual(later["tools"], earlier["tools"])
            self.assertEqual(later["messages"][: len(earlier["messages"])], earlier["messages"])

    def test_streamed_compaction_is_reported_and_sent_back_whole(self):
        agent = self.make_agent(
            [
                [SUMMARY, {"type": "text", "text": "Picking up where we left off."}],
                [{"type": "text", "text": "Done."}],
            ]
        )

        events = list(agent.stream_message("Continue"))
        agent.send_message("And now?")

        self.assertEqual([e.kind for e in events], ["compaction", "text"])
        self.assertEqual(events[1].text, "Picking up where we left off.")
        echoed = self.api.requests[1]["body"]["messages"][1]["content"]
        self.assertEqual(echoed[0], SUMMARY)

    def test_streamed_compaction_sent_as_a_delta_is_sent_back_whole(self):
        unsigned = {"type": "compaction", "content": "Earlier: ORDER_1 started."}
        agent = self.make_agent(
            [
                [unsigned, {"type": "text", "text": "Picking up where we left off."}],
                [{"type": "text", "text": "Done."}],
            ]
        )

        events = list(agent.stream_message("Continue"))
        agent.send_message("And now?")

        self.assertEqual([e.kind for e in events], ["compaction", "text"])
        echoed = self.api.requests[1]["body"]["messages"][1]["content"]
        self.assertEqual(echoed[0], unsigned)

    def test_non_streamed_compaction_is_sent_back_whole(self):
        agent = self.make_agent(
            [
                [SUMMARY, {"type": "text", "text": "Picking up where we left off."}],
                [{"type": "text", "text": "Done."}],
            ]
        )

        self.assertEqual(agent.send_message("Continue"), "Picking up where we left off.")
        agent.send_message("And now?")

        echoed = self.api.requests[1]["body"]["messages"][1]["content"]
        self.assertEqual(echoed[0], SUMMARY)


if __name__ == "__main__":
    unittest.main()
