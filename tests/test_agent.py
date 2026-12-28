"""Offline tests for the agent loop: Claude's review of the small plant, a tick a turn.

Claude is replaced by a scripted chat model, or by the real model class against a mocked API, so
these run without credentials or network access.
"""

import json
import logging
import re
import tempfile
import time
import unittest
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx2
from anthropic import DefaultHttpxClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from digital_factory.agent.claude import COMPACTION_BETA, COMPACTION_TRIGGER_TOKENS, make_claude
from digital_factory.agent.control import FactoryAgent
from digital_factory.agent.conversation import (
    MAX_REQUESTS_PER_TURN,
    REFUSAL_TEXT,
    autopilot_message_id,
)
from digital_factory.agent.usage import USAGE_AT_START, RequestUsage, is_reported
from digital_factory.decision_log import DecisionLog
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.policies.base import PlannerSettings, planner_tick
from digital_factory.policies.registry import REVIEWED_PLANNER, make_planner

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SMALL = load(CONFIGS / "small.toml")
PLANNER = make_planner(REVIEWED_PLANNER, SMALL)
OVERLOADED = RuntimeError("overloaded")  # a request that fails
CLAUDE, PLANS = "agent:ScriptedChatModel", f"planner:{REVIEWED_PLANNER}"  # who decided, in a row


class ScriptedChatModel(BaseChatModel):
    """Returns pre-written replies in order and records what it was sent. An exception among the
    replies is raised instead, as a failed request is; so is one when no reply is left."""

    replies: list[Any]  # AIMessage or Exception
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _next_reply(self, messages) -> AIMessage:
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next_reply(messages))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        # Used instead of _generate when the reply is being streamed: the text
        # word by word, then the tool calls, as a real chat model sends them.
        reply = self._next_reply(messages)
        for word in re.findall(r"\S+\s*", reply.text):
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


def tool_calls(*calls: tuple[str, dict], text: str = "") -> AIMessage:
    """A reply that calls these tools, each given as (name, args), at once."""
    return AIMessage(
        content=text,
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{i}"} for i, (name, args) in enumerate(calls)
        ],
    )


class AgentTest(unittest.TestCase):
    """A small plant, seed 0, whose agent answers from a script and keeps a decision log."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.decisions = DecisionLog(str(Path(folder.name) / "plant.db"))
        self.plant = EmulatedPlant(SMALL, seed=0)

    def make_agent(self, *replies, planner=PLANNER):
        self.llm = ScriptedChatModel(replies=list(replies))
        settings = PlannerSettings.default(SMALL)
        return FactoryAgent(self.plant, planner, settings, self.decisions, self.llm)

    def rows(self):
        """The decision rows by (tick, who)."""
        return {(row["tick"], row["who"]): row for row in self.decisions.read()}

    def waiting_job(self):
        """A job that waits behind another once the planner has planned the tick the plant is at."""
        planned = self.plant.clone()
        planner_tick(planned, PLANNER, PlannerSettings.default(SMALL))
        return next(m.queue[1] for m in planned.snapshot().machines if len(m.queue) > 1)

    def results(self, call):
        """The text of the tool results Claude was sent last in one of its requests."""
        return [m.text for m in self.llm.calls[call] if m.type == "tool"]


class TestTurn(AgentTest):
    def test_a_supervised_turn_reads_moves_a_job_and_replies_in_one_tick(self):
        job = self.waiting_job()
        move = {"job": job, "machine": "M02", "position": 0}
        agent = self.make_agent(
            tool_calls(("get_overview", {})),
            tool_calls(("move_job", move), text="Moving it."),
            AIMessage("Moved it ahead."),
            AIMessage("Nothing needs changing."),
        )

        self.assertEqual(agent.send_message("Anything urgent?"), "Moved it ahead.")

        self.assertEqual(self.plant.clock, 1)
        planned, reviewed = self.decisions.read()
        self.assertEqual(
            [(r["tick"], r["who"], r["mode"], r["prompt"]) for r in (planned, reviewed)],
            [(0, PLANS, "supervised", None), (0, CLAUDE, "supervised", "Anything urgent?")],
        )
        self.assertIn(f"The planner this tick: {planned['note']}", self.results(1)[0])
        self.assertEqual({a["kind"] for a in planned["actions"]}, {"queue_job"})
        self.assertEqual(reviewed["reads"], ["get_overview"])
        (change,) = reviewed["actions"]
        self.assertEqual(
            (change["kind"], change["args"], change["applied"]), ("move_job", move, True)
        )
        # The state it saw is the one the planner left.
        self.assertEqual(planned["state"]["totals"]["jobs_queued"], 0)
        self.assertEqual(reviewed["state"]["totals"]["jobs_queued"], len(planned["actions"]))
        cover = {"F002": 6, "F004": 6}
        self.assertEqual(reviewed["settings"], {"stock_cover": cover, "locks": []})
        self.assertEqual(reviewed["note"], "Moved it ahead.")

        # The next turn goes on in the same conversation, at the next tick.
        agent.send_message("And now?")
        self.assertEqual(self.plant.clock, 2)
        self.assertEqual([type(m) for m in self.llm.calls[-1]].count(SystemMessage), 1)
        self.assertEqual(self.llm.calls[-1][0].text, agent.system_instruction)
        self.assertIn(self.plant.rules_text(), agent.system_instruction)
        texts = [m.text for m in self.llm.calls[-1] if m.type != "tool"]
        self.assertEqual(texts[-2:], ["Moved it ahead.", "And now?"])

    def test_a_turn_streams_its_steps_and_the_session_keeps_them(self):
        agent = self.make_agent(
            tool_calls(("get_machine", {"machine": "M01"}), text="Looking first."),
            AIMessage("All good."),
        )
        message_id = autopilot_message_id()

        events = list(agent.stream_message("Review.", session_id="s", message_id=message_id))

        kinds = ["text", "text", "tool_call", "tool_result", "text", "text"]
        call, result = events[2:4]
        self.assertEqual([e.kind for e in events], kinds)
        self.assertEqual("".join(e.text for e in events[4:]), "All good.")
        self.assertEqual((call.tool_name, call.tool_args), ("get_machine", {"machine": "M01"}))
        self.assertEqual(result.tool_call_id, call.tool_call_id)
        self.assertIn("M01 (G1): health 100%", result.text)
        (turn,) = agent.turns(session_id="s")
        self.assertEqual((turn.prompt, turn.message_id), ("Review.", message_id))
        self.assertTrue(turn.autopilot)
        self.assertEqual([e.text for e in turn.events][::3], ["Looking first.", "All good."])
        self.assertEqual(agent.turns(session_id="other"), [])
        self.assertEqual({row["mode"] for row in self.decisions.read()}, {"closed-loop"})

    def test_a_refusal_and_an_error_end_the_turn_without_a_tick(self):
        refusal = AIMessage("", response_metadata={"stop_reason": "refusal"})
        agent = self.make_agent(refusal, refusal, OVERLOADED, OVERLOADED)
        with self.assertLogs("digital_factory.agent", "ERROR"):
            replies = [agent.send_message("Go on")]
            events = [*agent.stream_message("Go on"), *agent.stream_message("Go on")]
            replies.append(agent.send_message("Go on"))

        self.assertEqual(replies, [REFUSAL_TEXT, "System Error: overloaded"])
        self.assertEqual(
            [(e.kind, e.text) for e in events], [("refusal", REFUSAL_TEXT), ("error", "overloaded")]
        )
        self.assertEqual(self.plant.clock, 0)
        self.assertEqual([who for _, who in self.rows()], [PLANS])

    def test_a_turn_that_never_ends_fails_and_the_conversation_goes_on(self):
        look = tool_calls(("get_overview", {}))
        agent = self.make_agent(*[look] * MAX_REQUESTS_PER_TURN, AIMessage("Enough."))

        with self.assertLogs("digital_factory.agent", "ERROR"):
            *_, error = agent.stream_message("Review.")

        self.assertEqual(error.kind, "error")
        self.assertIn(f"within {MAX_REQUESTS_PER_TURN} requests", error.text)
        self.assertEqual((len(self.llm.calls), self.plant.clock), (MAX_REQUESTS_PER_TURN, 0))
        self.assertEqual(agent.send_message("Stop looking."), "Enough.")
        # Every tool call it is sent has its result: the API refuses a conversation without.
        self.assertEqual(len(self.results(-1)), MAX_REQUESTS_PER_TURN)

    def test_tools_called_at_once_run_in_order_and_a_failing_one_is_reported(self):
        job, apply = self.waiting_job(), self.plant.apply

        def odd(action):
            if action.kind == "hold_job":
                time.sleep(0.05)  # a release run beside it would come first, and be refused
            if action.kind == "repair_machine":
                raise RuntimeError("sensor offline")
            return apply(action)

        self.plant.apply = odd
        agent = self.make_agent(
            tool_calls(
                ("hold_job", {"job": job}),
                ("release_job", {"job": job}),
                ("repair_machine", {"machine": "M01"}),
                ("move_job", {"job": job, "machine": "M01", "position": "first"}),
            ),
            AIMessage("Two of them failed."),
        )

        with self.assertLogs("digital_factory.agent", "ERROR"):
            self.assertEqual(agent.send_message("Try these"), "Two of them failed.")

        held, released, repaired, moved = self.results(1)
        self.assertIn(f"Job {job} released: ", released)
        self.assertIn("sensor offline", repaired)
        self.assertIn("position", moved)
        statuses = [m.status for m in self.llm.calls[1] if m.type == "tool"]
        self.assertEqual(statuses, ["success", "success", "error", "error"])
        self.assertEqual([a["ok"] for a in self.rows()[0, CLAUDE]["actions"]], [True, True])


class TestOneTickIsPlannedOnce(AgentTest):
    def test_a_turn_after_a_failed_one_goes_on_with_its_plan_and_its_changes(self):
        agent = self.make_agent(
            tool_calls(("set_stock_cover", {"family": "F002", "ticks": 40})),
            OVERLOADED,
            tool_calls(("get_overview", {})),
            AIMessage("The cover of F002 is 40 ticks now."),
            AIMessage("Nothing needs changing."),
        )
        with self.assertLogs("digital_factory.agent", "ERROR"):
            agent.send_message("Stock more of F002")
        jobs, planned = self.plant.snapshot().jobs, self.rows()[0, PLANS]

        agent.send_message("Did that work?")

        # A second plan would have queued jobs for the new cover, and replaced the planner's row.
        self.assertEqual(self.plant.clock, 1)
        self.assertEqual(self.rows()[0, PLANS], planned)
        self.assertIn(f"The planner this tick: {planned['note']}", self.results(3)[-1])
        self.assertLessEqual({j.id for j in self.plant.snapshot().jobs}, {j.id for j in jobs})
        reviewed = self.rows()[0, CLAUDE]
        self.assertEqual([a["kind"] for a in reviewed["actions"]], ["set_stock_cover"])
        self.assertEqual(reviewed["reads"], ["get_overview"])
        self.assertEqual(reviewed["settings"]["stock_cover"]["F002"], 40)

        agent.send_message("Continue")

        # The next tick is planned with the new cover, and Claude's record starts afresh.
        planned = self.rows()[1, PLANS]
        self.assertEqual(planned["settings"]["stock_cover"]["F002"], 40)
        self.assertIn("F002", {a["args"]["sku"][:4] for a in planned["actions"]})
        self.assertEqual(self.rows()[1, CLAUDE]["actions"], [])

    def test_a_failed_turn_is_recorded_on_its_own_once_and_keeps_its_changes_at_its_tick(self):
        job = self.waiting_job()
        agent = self.make_agent(
            tool_calls(("hold_job", {"job": job})), OVERLOADED,
            tool_calls(("release_job", {"job": job})), AIMessage("Released it."),
            OVERLOADED, AIMessage("Nothing needs changing."),
        )  # fmt: skip
        with self.assertLogs("digital_factory.agent", "ERROR"):
            list(agent.stream_message("Review.", message_id=autopilot_message_id()))
            agent.record_unfinished_turn("It failed.")
            row = self.rows()[0, CLAUDE]
            self.assertEqual((row["mode"], row["note"]), ("closed-loop", "It failed."))
            self.assertEqual([a["kind"] for a in row["actions"]], ["hold_job"])

            # A person's message at the same tick: its row replaces that one, and loses nothing.
            agent.send_message("Release it")
            agent.record_unfinished_turn("Not again")
            row = self.rows()[0, CLAUDE]
            self.assertEqual((row["mode"], row["note"]), ("supervised", "Released it."))
            self.assertEqual([a["kind"] for a in row["actions"]], ["hold_job", "release_job"])

            # The caller moves the plant on after a failed turn: the next tick is planned.
            agent.send_message("Continue")
        self.plant.tick()
        agent.send_message("Continue")
        self.assertEqual(self.plant.clock, 3)
        self.assertEqual([tick for tick, who in self.rows() if who != CLAUDE], [0, 1, 2])
        self.assertEqual(self.rows()[2, CLAUDE]["actions"], [])

    def test_without_a_planner_the_caller_hands_over_each_ticks_plan(self):
        agent = self.make_agent(
            *[tool_calls(("get_overview", {})), AIMessage("Fine.")] * 2, planner=None
        )
        plan = planner_tick(self.plant, PLANNER, agent.tools.settings)
        agent.begin_tick(plan)

        agent.send_message("Review.", session_id="1")
        agent.send_message("Review.", session_id="2")

        self.assertIn(f"The planner this tick: {plan.note}", self.results(1)[0])
        self.assertIn("The planner this tick: not known.", self.results(3)[0])
        self.assertEqual(list(self.rows()), [(0, CLAUDE), (1, CLAUDE)])


# --- The real Claude model class, against a mocked API ---

TEXT = {"type": "text", "text": "Nothing needs changing."}
SUMMARY = {"type": "compaction", "content": "Earlier: J1 was moved."}


def block_events(index: int, block: dict) -> list[dict]:
    """The server-sent events of one content block of a streamed reply."""
    start, delta = block, None
    if block["type"] == "text":
        start, delta = {**block, "text": ""}, {"type": "text_delta", "text": block["text"]}
    elif block["type"] == "tool_use":
        start = {**block, "input": {}}
        delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
    elif "signature" not in block:
        # A compaction block as threshold compaction sends it, on Claude Opus 5.5 and Haiku 5.5
        # in live checks: only the type at the start. A signed one, which on-demand compaction
        # sent, comes whole at the start, with no delta.
        start = {"type": "compaction"}
        delta = {
            "type": "compaction_delta", "content": block["content"], "encrypted_content": None
        }  # fmt: skip
    events = [{"type": "content_block_start", "index": index, "content_block": start}]
    if delta is not None:
        events.append({"type": "content_block_delta", "index": index, "delta": delta})
    return [*events, {"type": "content_block_stop", "index": index}]


class MockClaudeAPI:
    """A stand-in for the Anthropic Messages API, for the real Claude model class.

    Each reply is a list of content blocks. Streaming requests get them as
    server-sent events, shaped as the API sends them; others get plain JSON.
    Every request body and its headers are recorded. `usage` is what a reply
    reports as it starts, `delta_usage` what it reports at its end; a reply
    that isn't streamed reports both at once. `stops` are the stop reasons of
    the first replies; the others stop as their blocks say.
    """

    usage = {"input_tokens": 10, "output_tokens": 5}
    delta_usage = {"output_tokens": 5}

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.stops = []

    def client(self):
        return DefaultHttpxClient(transport=httpx2.MockTransport(self.handle))

    def handle(self, request):
        body = json.loads(request.content)
        timeout = request.extensions["timeout"]
        self.requests.append({"body": body, "headers": dict(request.headers), "timeout": timeout})
        content = self.replies.pop(0)
        stop = "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn"
        stop = self.stops.pop(0) if self.stops else stop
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
        end = {"stop_reason": stop, "stop_sequence": None}
        events = [
            {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}},
            *(event for i, block in enumerate(content) for event in block_events(i, block)),
            {"type": "message_delta", "delta": end, "usage": self.delta_usage},
            {"type": "message_stop"},
        ]
        sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})


def claude_agent(api: MockClaudeAPI, config=SMALL) -> FactoryAgent:
    """An agent on a new plant, with the real model class talking to the mocked API."""
    llm = make_claude("claude-opus-5-5", api_key="mock-key", http_client=api.client())
    return FactoryAgent(
        EmulatedPlant(config, seed=0), PLANNER, PlannerSettings.default(config), llm=llm
    )


class TestClaudeRequests(unittest.TestCase):
    def test_requests_turn_on_caching_and_compaction_and_repeat_the_one_before(self):
        # The cache only helps if every request starts with the previous one, byte for byte.
        look = {"type": "tool_use", "id": "toolu_1", "name": "get_overview", "input": {}}
        api = MockClaudeAPI([[TEXT, look], [TEXT], [TEXT]])
        agent = claude_agent(api)

        list(agent.stream_message("Review."))
        agent.send_message("How is it going?")

        first, cache = api.requests[0]["body"], {"type": "ephemeral"}
        self.assertEqual(first["cache_control"], cache)
        self.assertEqual(
            first["system"],
            [{"type": "text", "text": agent.system_instruction, "cache_control": cache}],
        )
        trigger = {"type": "input_tokens", "value": COMPACTION_TRIGGER_TOKENS}
        self.assertEqual(
            first["context_management"],
            {"edits": [{"type": "compact_20260112", "trigger": trigger}]},
        )
        self.assertIn(COMPACTION_BETA, api.requests[0]["headers"]["anthropic-beta"])
        for earlier, later in pairwise(request["body"] for request in api.requests):
            self.assertEqual(later["system"], earlier["system"])
            self.assertEqual(later["tools"], earlier["tools"])
            self.assertEqual(later["messages"][: len(earlier["messages"])], earlier["messages"])
        # Streamed or not, a silent connection is given up after 10 minutes.
        self.assertEqual([request["timeout"]["read"] for request in api.requests], [600] * 3)

    def test_nothing_of_a_reply_cut_off_or_refused_is_carried_out_or_sent_back(self):
        logging.disable(logging.ERROR)  # a failed turn is logged as an error
        self.addCleanup(logging.disable, logging.NOTSET)
        cover = {"family": "F002", "ticks": 4}  # of 40, say
        call = {"type": "tool_use", "id": "toolu_1", "name": "set_stock_cover", "input": cover}
        for stop, kind, text in (
            ("max_tokens", "error", "cut off: it reached the limit of 16,000 output tokens"),
            ("model_context_window_exceeded", "error", "cut off: the conversation fills"),
            ("refusal", "refusal", REFUSAL_TEXT),
        ):
            with self.subTest(stop):
                api = MockClaudeAPI([[TEXT, call], [TEXT]])
                api.stops = [stop]
                agent = claude_agent(api)

                events = list(agent.stream_message("Stock more of F002."))
                agent.send_message("And now?")

                self.assertEqual([e.kind for e in events], ["text", kind])
                self.assertIn(text, events[-1].text)
                self.assertEqual((agent.tools.turn.actions, len(agent.usage)), ([], 2))
                sent = api.requests[1]["body"]["messages"]
                self.assertEqual({message["role"] for message in sent}, {"user"})

    def test_a_streamed_compaction_block_is_reported_and_sent_back_whole(self):
        for block in (SUMMARY, {**SUMMARY, "signature": "sig_c", "tool_changes": []}):
            with self.subTest(block=block):
                api = MockClaudeAPI([[block, TEXT], [TEXT]])
                agent = claude_agent(api)

                events = list(agent.stream_message("Continue"))
                agent.send_message("And now?")

                self.assertEqual([e.kind for e in events], ["compaction", "text"])
                self.assertEqual(api.requests[1]["body"]["messages"][1]["content"][0], block)

    def test_a_reply_s_usage_report_is_counted_once_streamed_or_not(self):
        counts = {
            "input_tokens": 1_000,
            "cache_creation_input_tokens": 2_000,
            "cache_read_input_tokens": 120_000,
        }
        lifetimes = {"ephemeral_5m_input_tokens": 1_500, "ephemeral_1h_input_tokens": 500}
        compaction = {"type": "compaction", "input_tokens": 90_000, "output_tokens": 3_000}
        for streamed in (True, False):
            with self.subTest(streamed=streamed):
                api = MockClaudeAPI([[TEXT]])
                api.usage = {**counts, "cache_creation": lifetimes, "output_tokens": 1}
                api.delta_usage = {**counts, "output_tokens": 400, "iterations": [compaction]}
                agent = claude_agent(api)

                if streamed:
                    list(agent.stream_message("Review."))
                else:
                    agent.send_message("Review.")

                self.assertEqual(
                    agent.usage,
                    [
                        RequestUsage(90_000, 0, 0, 3_000, compaction=True),
                        RequestUsage(1_000, 2_000, 120_000, 400, cache_write_1h=500),
                    ],
                )
                self.assertEqual(agent.unreported_requests, 0)
        # A stream that broke off reported its start alone, and a stand-in reports nothing.
        started = {USAGE_AT_START: {"input_tokens": 1_000, "output_tokens": 1}}
        self.assertFalse(is_reported(AIMessage("Cut", response_metadata=started)))
        self.assertFalse(is_reported(AIMessage("Fine.")))

    def test_on_the_large_plant_the_instruction_and_the_tools_stay_under_16000_characters(self):
        api = MockClaudeAPI([[TEXT]])
        claude_agent(api, load(CONFIGS / "large.toml")).send_message("Review.")

        body = api.requests[0]["body"]

        self.assertEqual(len(body["tools"]), 10)
        size = len(body["system"][0]["text"]) + len(json.dumps(body["tools"]))
        self.assertLess(size, 16_000)
        self.assertNotIn("{rules}", body["system"][0]["text"])


if __name__ == "__main__":
    unittest.main()
