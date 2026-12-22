"""The control logic (the "Brain") of Digital Factory: Claude reviews the plant's schedule.

A LangGraph tool-calling loop driven by Claude. Each turn is one tick of the
plant: the planner schedules it, Claude reviews the schedule and may change
it, and the plant moves on.

    START -> begin_turn -> agent -> tools -> agent -> ... -> advance_clock -> END

`begin_turn` carries out the planner's part of the tick (`planner_tick`) and
notes the state it leaves. The `agent` node asks Claude what to do next; if it
answered with tool calls, the `tools` node runs them on the plant, one after
another, and loops back. Once Claude answers in plain text its turn is over:
`advance_clock` records the decision in the decision log, if the agent has
one, and moves the plant on by one tick, unless the autopilot started the
turn: it does that itself. The plant, reached through its interface (`Plant`),
stays the single source of truth: the graph state only carries the
conversation, checkpointed per session.

A turn that fails before then, or that Claude refuses, ends there, and the
clock stays where it was, so another turn may follow at the same tick. The
tick is planned once all the same: the turn that follows reviews the schedule
as the failed one left it, and its row in the decision log holds what both of
them read and changed. A turn also fails when the API cuts a reply off
(CUT_OFF), and when it reaches MAX_REQUESTS_PER_TURN. Of a reply that was cut
off or refused nothing is carried out, and nothing is sent back to Claude.

The loop runs in three modes, which the decision log records:

- supervised: a person's message starts each turn;
- closed-loop control (the autopilot): a standing message does, which carries
  an id of its own (`autopilot_message_id`), and no person decides. The tick
  belongs to `agent/autopilot.py`, which has it planned before the turn and
  moves the plant on after it, whether or not the turn failed;
- shadow: the plant the agent is given applies no action. The caller does the
  planner's part on the real plant, so the agent has no planner of its own and
  is handed each tick's plan (`FactoryAgent.begin_tick`).

Every request resends the whole session, so two API features keep long
sessions affordable and working:

- Prompt caching: each request repeats the previous one and adds to the end,
  so the repeated part is read from Anthropic's cache at a fraction of the
  price. The history is only ever appended to, never edited, which keeps the
  cache valid (and keeps Claude's earlier thinking blocks valid too).
- Server-side compaction: once a request passes COMPACTION_TRIGGER_TOKENS,
  the API summarizes the earlier conversation into a compaction block at the
  start of Claude's reply, and from then on ignores everything before it.
"""

import logging
import os
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import takewhile
from pathlib import Path
from typing import Any

from anthropic.types import RawMessageStreamEvent
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from digital_factory.agent.tools import PlantTools
from digital_factory.agent.usage import USAGE_AT_START, RequestUsage, is_reported, request_usage
from digital_factory.decision_log import DecisionLog, DecisionRecord
from digital_factory.plant.interface import Plant
from digital_factory.policies.base import Plan, Planner, PlannerSettings, planner_tick

# Override with the DIGITAL_FACTORY_MODEL environment variable (e.g. claude-sonnet-5-5).
DEFAULT_MODEL = "claude-opus-5-5"

REFUSAL_TEXT = "The model declined to answer this request."

# Summarize the session once a request reaches this many input tokens. The
# API's default; it accepts 50,000 at the lowest.
COMPACTION_TRIGGER_TOKENS = 150_000
COMPACTION_BETA = "compact-2026-01-12"

CACHE = {"type": "ephemeral"}

# The longest reply, in output tokens, thinking included: the API cuts it off there.
MAX_OUTPUT_TOKENS = 16_000
# Seconds a request waits on a silent connection. The Anthropic SDK's default,
# which LangChain switches off unless it is given one.
REQUEST_TIMEOUT = 600.0
# A turn takes a few requests. One that reaches this many isn't coming to an end.
MAX_REQUESTS_PER_TURN = 50

# Why the API cut a reply off, by the reply's stop reason. Its last tool call may be cut
# short too, and LangChain completes such a call's JSON, so that it looks whole.
CUT_OFF = {
    "max_tokens": f"it reached the limit of {MAX_OUTPUT_TOKENS:,} output tokens",
    "model_context_window_exceeded": "the conversation fills the model's context window",
}

# The system instruction's template sits next to this module. The plant's
# rules, in words, take the place of RULES_PLACEHOLDER.
SYSTEM_INSTRUCTION_PATH = Path(__file__).with_name("system_instruction.txt")
RULES_PLACEHOLDER = "{rules}"

# How the id of a message sent by the autopilot rather than a person starts.
AUTOPILOT_ID_PREFIX = "autopilot-"

logger = logging.getLogger(__name__)


def load_system_instruction(plant: Plant) -> str:
    """The system instruction Claude reads for `plant`: the template next to this module with
    the plant's rules in words (`Plant.rules_text()`) filled in."""
    template = SYSTEM_INSTRUCTION_PATH.read_text(encoding="utf-8").strip()
    return template.replace(RULES_PLACEHOLDER, plant.rules_text())


# --- Claude, through LangChain ---


class ClaudeChatModel(ChatAnthropic):
    """ChatAnthropic that keeps a streamed compaction block whole, and the API's usage report.

    langchain-anthropic 1.9 builds a streamed compaction block from its
    `compaction_delta` event alone and ignores the block's start event. That
    is enough for the threshold compaction this agent uses: in live checks
    on Claude Opus 5.5 and Haiku 5.5 its start event carried only the block's
    type. But the API also sends compaction blocks whole on the start event,
    summary and `signature` included, with no delta (on-demand compaction
    does, on both models), and LangChain then loses the block entirely. This
    keeps whatever the start event carries, so the agent stays correct if
    threshold blocks ever arrive that way too.

    A streamed reply's own usage report would otherwise be lost: LangChain
    keeps only its summary of it. This keeps the report of the stream's start
    and of its end on the reply (see `agent/usage.py`), for pricing.
    """

    def _make_message_chunk_from_anthropic_event(
        self,
        event: RawMessageStreamEvent,
        *,
        stream_usage: bool,
        coerce_content_to_string: bool,
        block_start_event: RawMessageStreamEvent | None,
    ) -> tuple[AIMessageChunk | None, RawMessageStreamEvent | None]:
        if (
            event.type == "content_block_start"
            and getattr(event.content_block, "type", None) == "compaction"
        ):
            block = event.content_block.model_dump(exclude_none=True)
            block["index"] = event.index
            return AIMessageChunk(content=[block]), event

        chunk, block_start_event = super()._make_message_chunk_from_anthropic_event(
            event,
            stream_usage=stream_usage,
            coerce_content_to_string=coerce_content_to_string,
            block_start_event=block_start_event,
        )
        if (
            chunk is not None
            and event.type == "content_block_delta"
            and event.delta.type == "compaction_delta"
            and getattr(getattr(block_start_event, "content_block", None), "content", None)
        ):
            # The start event already carried the summary: don't add it twice.
            for block in chunk.content:
                block.pop("content", None)
        if chunk is not None:
            _keep_usage_report(event, chunk)
        return chunk, block_start_event


def _keep_usage_report(event: RawMessageStreamEvent, chunk: AIMessageChunk) -> None:
    """Keep the usage the API reports at a stream's start and end, under different keys.

    LangChain adds up numbers stored under the same key when it joins a
    stream's pieces, so one key for both would count the input twice.
    """
    if event.type == "message_start":
        chunk.response_metadata[USAGE_AT_START] = event.message.usage.model_dump(exclude_none=True)
    elif event.type == "message_delta":
        chunk.response_metadata["usage"] = event.usage.model_dump(exclude_none=True)


def make_claude(model: str, **overrides: Any) -> ClaudeChatModel:
    """Claude with prompt caching and server-side compaction turned on."""
    settings = dict(
        model=model,
        max_tokens=MAX_OUTPUT_TOKENS,
        timeout=REQUEST_TIMEOUT,
        effort="medium",
        betas=[COMPACTION_BETA],
        context_management={
            "edits": [
                {
                    "type": "compact_20260112",
                    "trigger": {"type": "input_tokens", "value": COMPACTION_TRIGGER_TOKENS},
                }
            ]
        },
        # Automatic caching: the API puts a cache breakpoint on the last block
        # of each request, so the next request reads everything before it.
        model_kwargs={"cache_control": CACHE},
    )
    settings.update(overrides)
    return ClaudeChatModel(**settings)


def is_stand_in(llm: object) -> bool:
    """Whether `llm` is a chat model that isn't Claude's, such as the tests' scripted one.

    False for Claude's model class, and for anything that isn't a chat model
    itself: what is wrapped around a model (`bind`, `with_fallbacks`) hides
    which one it calls.
    """
    return isinstance(llm, BaseChatModel) and not isinstance(llm, ChatAnthropic)


# --- A turn, as events ---


@dataclass
class AgentEvent:
    """One step of a turn, as `FactoryAgent.stream_message` reports it.

    kind is one of:
      "text"        a piece of Claude's reply (`text`)
      "tool_call"   Claude called a tool (`tool_call_id`, `tool_name`, `tool_args`)
      "tool_result" that tool's result (`tool_call_id`, `tool_name`, `text`, `is_error`)
      "refusal"     Claude declined the request (`text`); the clock did not advance
      "compaction"  the earlier conversation was summarized to make room
      "error"       the turn failed (`text`); the clock did not advance
      "fallback"    closed-loop control only, after an "error" or a "refusal": the planner's
                    schedule stood (`text`), and the plant moved on (`agent/autopilot.py`)
    """

    kind: str
    text: str = ""
    tool_call_id: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    is_error: bool = False


@dataclass
class Turn:
    """One turn of a session, as plain data: what the chat UI redraws.

    `prompt` is the text of the message that started the turn: a person's, or
    the autopilot's standing message (then `autopilot` is True). `message_id`
    is that message's id. `events` are the turn's steps in the kinds
    `stream_message` reports, except that each of Claude's replies is one
    "text" event with its whole text (empty when it only called tools). A
    failed turn's error isn't stored in the session, so it has no "error"
    event. `preface` is what Claude was sent ahead of a person's own words,
    which `prompt` holds alone.
    """

    prompt: str
    message_id: str
    autopilot: bool
    events: list[AgentEvent] = field(default_factory=list)
    preface: str = ""


def autopilot_message_id() -> str:
    """An id for an autopilot message, so it can be told apart from a person's."""
    return f"{AUTOPILOT_ID_PREFIX}{uuid.uuid4()}"


def is_autopilot(message: BaseMessage | None) -> bool:
    """Whether this message was sent by the autopilot rather than a person."""
    return isinstance(message, HumanMessage) and (message.id or "").startswith(AUTOPILOT_ID_PREFIX)


def _opening_message(message: str, preface: str, message_id: str | None) -> HumanMessage:
    """The message that starts a turn. A preface goes in a text block of its own, so that no
    wording of either can blur where the person's words begin (`_opened_turn` reads it back)."""
    if not preface:
        return HumanMessage(message, id=message_id)
    blocks = [{"type": "text", "text": text} for text in (f"{preface}\n\n", message)]
    return HumanMessage(blocks, id=message_id)


def _opened_turn(message: HumanMessage) -> Turn:
    """The turn that a stored message started, with no events yet."""
    preface, prompt = "", message.text
    if isinstance(message.content, list):
        preface, prompt = (block["text"] for block in message.content)
    return Turn(prompt, message.id or "", is_autopilot(message), preface=preface.rstrip())


def _started_by(messages: list[BaseMessage]) -> HumanMessage | None:
    """The message that started the last turn of a conversation."""
    return next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)


def is_refusal(message: BaseMessage) -> bool:
    """Whether Claude declined the request in this reply."""
    return message.response_metadata.get("stop_reason") == "refusal"


def _requests_made(messages: list[BaseMessage]) -> int:
    """How many requests to Claude the last turn of a conversation has made: its replies."""
    turn = takewhile(lambda message: not isinstance(message, HumanMessage), reversed(messages))
    return sum(isinstance(message, AIMessage) for message in turn)


def has_compaction(message: BaseMessage) -> bool:
    """Whether this reply starts with a summary of the earlier conversation."""
    return isinstance(message.content, list) and any(
        isinstance(block, dict) and block.get("type") == "compaction" for block in message.content
    )


def _tool_call_event(call: ToolCall) -> AgentEvent:
    return AgentEvent(
        "tool_call",
        tool_call_id=call["id"] or "",
        tool_name=call["name"],
        tool_args=call["args"],
    )


def _tool_result_event(message: ToolMessage) -> AgentEvent:
    return AgentEvent(
        "tool_result",
        text=message.text,
        tool_call_id=message.tool_call_id,
        tool_name=message.name or "",
        is_error=message.status == "error",
    )


def _chunk_events(
    chunk: BaseMessage, metadata: dict[str, Any], compactions_seen: set[tuple[Any, ...]]
) -> Iterator[AgentEvent]:
    """The events of one streamed piece of a node's output: Claude's reply as it is written."""
    if metadata.get("langgraph_node") != "agent" or not isinstance(chunk, AIMessage):
        return
    if has_compaction(chunk):
        # A streamed compaction block arrives in two pieces.
        indexes = (
            block.get("index")
            for block in chunk.content
            if isinstance(block, dict) and block.get("type") == "compaction"
        )
        key = (chunk.id, *indexes)
        if key not in compactions_seen:
            compactions_seen.add(key)
            yield AgentEvent("compaction")
    if chunk.text:
        yield AgentEvent("text", text=chunk.text)


def _update_events(updates: dict[str, Any]) -> Iterator[AgentEvent]:
    """The events of each node's finished output: tool calls and their results."""
    for update in updates.values():
        for message in (update or {}).get("messages", []):
            if isinstance(message, AIMessage):
                if is_refusal(message):
                    yield AgentEvent("refusal", text=REFUSAL_TEXT)
                for call in message.tool_calls:
                    yield _tool_call_event(call)
            elif isinstance(message, ToolMessage):
                yield _tool_result_event(message)


def _stored_events(message: BaseMessage) -> list[AgentEvent]:
    """The events of one stored message of a turn: a reply of Claude's, or a tool result."""
    if isinstance(message, ToolMessage):
        return [_tool_result_event(message)]
    if not isinstance(message, AIMessage):
        return []
    events = [AgentEvent("compaction")] if has_compaction(message) else []
    if is_refusal(message):
        return [*events, AgentEvent("refusal", text=REFUSAL_TEXT)]
    events.append(AgentEvent("text", text=message.text))
    events.extend(_tool_call_event(call) for call in message.tool_calls)
    return events


# --- The loop ---


def _report_tool_error(e: Exception) -> str:
    """Turn a failed tool call into a result Claude can read and react to.

    Raising instead would abort the turn with an unanswered tool call left in
    the session history, which makes every later request in that session fail.
    """
    # The tool node catches the exception types this handler's annotation
    # names: `Exception` turns any failure of a tool into a result.
    logger.error("Factory tool failed: %r", e)
    return f"Tool failed: {e!r}"


def _after_reply(state: MessagesState) -> str:
    """Where a turn goes after Claude's reply: to the tools it called; to `advance_clock` once
    it answered in plain text; or, for a refused reply, to the end, with the clock unmoved."""
    if is_refusal(state["messages"][-1]):
        return END
    return "tools" if tools_condition(state) == "tools" else "advance_clock"


class FactoryAgent:
    """Runs a plant tick by tick: `planner` schedules it, and Claude reviews the schedule through
    the plant's tools (`tools`, a `PlantTools` on `plant` that starts from `settings`).

    With `planner` None the caller does the planner's part of each tick itself
    and hands its plan over with `begin_tick`.

    `decisions`, if given, gets a row from the planner and one from Claude at
    each tick. `llm` is the chat model; without one, a Claude model is made:
    `model`, or else the DIGITAL_FACTORY_MODEL environment variable's or
    DEFAULT_MODEL. `usage` holds the tokens of every request so far, and
    `unreported_requests` counts those whose tokens the API didn't report in
    full. A request that fails is in neither: its tokens can't be known.

    `before_request`, if set, is called before each request to Claude. What it
    raises ends the turn as a failed one, with the request unsent: the budget
    guard of a paid run stops a turn this way.
    """

    def __init__(
        self,
        plant: Plant,
        planner: Planner | None,
        settings: PlannerSettings,
        decisions: DecisionLog | None = None,
        llm: BaseChatModel | None = None,
        model: str | None = None,
    ) -> None:
        self.planner = planner
        self.tools = PlantTools(plant, settings)
        self.system_instruction = load_system_instruction(plant)
        self.decisions = decisions
        # The tick planned last, whose reads and changes `tools.turn` collects,
        # and whether some of them are in no decision row yet.
        self._tick: int | None = None
        self._unrecorded = False
        # The tokens of each request to Claude, and of each compaction, in order.
        self.usage: list[RequestUsage] = []
        self.unreported_requests = 0
        self.before_request: Callable[[], None] | None = None

        # The PlantTools functions become LangChain tools: the argument schema
        # comes from each function's signature and docstring, the description
        # from the tools' descriptions of this plant.
        self.lc_tools = [
            StructuredTool.from_function(
                func, name=name, description=self.tools.descriptions[name], parse_docstring=True
            )
            for name, func in self.tools.functions().items()
        ]

        if llm is None:
            # Credentials are resolved by the Anthropic SDK (ANTHROPIC_API_KEY,
            # or an `ant auth login` profile) on the first request.
            llm = make_claude(model or os.environ.get("DIGITAL_FACTORY_MODEL", DEFAULT_MODEL))
        self.model_name: str = getattr(llm, "model", type(llm).__name__)
        logger.info("FactoryAgent using %s via LangGraph.", self.model_name)
        self.llm = llm.bind_tools(self.lc_tools)

        # The session memory: one conversation per thread.
        self.checkpointer = InMemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self) -> CompiledStateGraph:
        builder = StateGraph(MessagesState)
        builder.add_node("begin_turn", self._begin_turn)
        builder.add_node("agent", self._call_model)
        builder.add_node("tools", ToolNode(self.lc_tools, handle_tool_errors=_report_tool_error))
        builder.add_node("advance_clock", self._advance_clock)
        builder.add_edge(START, "begin_turn")
        builder.add_edge("begin_turn", "agent")
        # Claude asked for tool calls -> run them; otherwise its turn is over
        # and is recorded, unless Claude refused: a refused turn ends like a
        # failed one, with the clock where it was.
        builder.add_conditional_edges(
            "agent",
            _after_reply,
            {"tools": "tools", "advance_clock": "advance_clock", END: END},
        )
        builder.add_edge("tools", "agent")
        builder.add_edge("advance_clock", END)
        return builder.compile(checkpointer=self.checkpointer)

    # --- The nodes ---

    def _begin_turn(self, state: MessagesState) -> dict[str, Any]:
        self.plan_tick(self._mode(state["messages"][-1]))
        self._unrecorded = True
        return {}

    def plan_tick(self, mode: str) -> None:
        """The planner's part of the plant's tick, its row recorded in `mode`, unless the tick
        is planned already.

        A turn does this first. The autopilot does it before the turn, so that
        an exception of the planner or the plant isn't taken for a failed turn.
        """
        # After a failed or refused turn the clock hasn't moved: planning again
        # would queue more jobs and replace the planner's row, and a new record
        # would lose what that turn changed when the next one's row replaces
        # its row.
        if self.tools.plant.snapshot().tick != self._tick:
            self.begin_tick(self._plan(mode))

    def _plan(self, mode: str) -> Plan | None:
        """The planner's part of the tick, with the stock covers Claude's changes left in force;
        None when the caller does it."""
        if self.planner is None:
            return None
        tools = self.tools
        return planner_tick(tools.plant, self.planner, tools.settings, self.decisions, mode=mode)

    def begin_tick(self, plan: Plan | None) -> None:
        """Start the review of the plant's tick, once `plan` has been carried out for it: the
        overview shows it, and the tick's turns don't plan again.

        An agent with a planner does this itself, on the first turn at each
        tick. The caller of one without calls it once a tick, before the turn;
        if it doesn't, the overview says that the plan isn't known.
        """
        self.tools.begin_turn(plan)
        self._tick = self.tools.turn.snapshot.tick

    def _model_input(self, state: MessagesState) -> list[BaseMessage]:
        # The system instruction is prepended on every call rather than stored
        # in the session, so the checkpointed history is only ever appended to.
        # Its cache breakpoint covers the tools and system prompt, which never
        # change, so they stay cached even when the conversation's entry moves
        # or a new conversation starts.
        system = SystemMessage(
            [{"type": "text", "text": self.system_instruction, "cache_control": CACHE}]
        )
        return [system, *state["messages"]]

    def _call_model(self, state: MessagesState) -> dict[str, Any]:
        # What is raised here ends the turn with every tool call in the session
        # answered: a call left without its result would fail each later request.
        if _requests_made(state["messages"]) >= MAX_REQUESTS_PER_TURN:
            raise RuntimeError(
                f"Claude didn't finish the turn within {MAX_REQUESTS_PER_TURN} requests"
            )
        if self.before_request is not None:
            self.before_request()
        reply = self.llm.invoke(self._model_input(state))
        self._count_tokens(reply)
        if why := CUT_OFF.get(reply.response_metadata.get("stop_reason")):
            raise RuntimeError(f"Claude's reply was cut off: {why}")
        if is_refusal(reply):
            # Only that Claude refused is kept: a refusal can break off a reply
            # that has called a tool. LangChain leaves an empty reply out of
            # the next request.
            reply = AIMessage("", id=reply.id, response_metadata=reply.response_metadata)
        return {"messages": [reply]}

    def _count_tokens(self, reply: BaseMessage) -> None:
        """Add the tokens of a request that was answered to `usage`, and log them."""
        steps = request_usage(reply)
        summarized = has_compaction(reply)
        if not is_reported(reply) or (summarized and not any(s.compaction for s in steps)):
            self.unreported_requests += 1
        for step in steps:
            self.usage.append(step)
            logger.info(
                "Claude %s: %d input tokens (%d uncached, %d written to cache, %d from cache), "
                "%d output.",
                "compaction" if step.compaction else "request",
                step.prompt,
                step.input,
                step.cache_write,
                step.cache_read,
                step.output,
            )
        if summarized:
            logger.info("Earlier conversation was summarized (server-side compaction).")

    def _advance_clock(self, state: MessagesState) -> dict[str, Any]:
        # The turn is over: record the decision, then let the plant work the
        # tick, one per completed turn. The autopilot works its ticks itself.
        messages = state["messages"]
        self._record_decision(messages, messages[-1].text)
        if not is_autopilot(_started_by(messages)):
            self.tools.plant.tick()
        return {}

    # --- The decision log ---

    def record_unfinished_turn(
        self, note: str, user_id: str = "user_default", session_id: str = "session_default"
    ) -> None:
        """Record a turn that failed or was refused, when the caller moves the plant on without
        another turn at its tick, or ends the run there.

        Its changes stand, so they belong in the decision log even though the
        turn didn't end. Does nothing if every turn so far is recorded.
        """
        if self._unrecorded:
            self._record_decision(self.history(user_id, session_id), note)

    def _record_decision(self, messages: list[BaseMessage], note: str) -> None:
        """Store Claude's decision at this tick in the decision log, if the agent has one."""
        self._unrecorded = False
        if self.decisions is None:
            return
        start = _started_by(messages)
        turn = self.tools.turn
        self.decisions.record(
            DecisionRecord(
                who=f"agent:{self.model_name}",
                mode=self._mode(start),
                tick=turn.snapshot.tick,
                state=turn.state,
                prompt=start.text if start is not None else None,
                reads=turn.reads,
                actions=turn.actions,
                settings=self.tools.settings,
                note=note,
            )
        )

    def _mode(self, start: BaseMessage | None) -> str:
        """The decision's mode, from the plant and the message that started the turn."""
        if not self.tools.plant.applies_actions:
            return "shadow"
        return "closed-loop" if is_autopilot(start) else "supervised"

    # --- Sessions ---

    @staticmethod
    def _config(user_id: str, session_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": f"{user_id}:{session_id}"},
            # When Claude calls several tools at once, run them one by one, in
            # its order: they share the plant, and the answer to a change
            # compares the plant before and after it.
            "max_concurrency": 1,
        }

    def send_message(
        self,
        message: str,
        user_id: str = "user_default",
        session_id: str = "session_default",
        preface: str = "",
    ) -> str:
        """Sends a message to the agent and returns its final text response. `preface` is as in
        `stream_message`."""
        config = self._config(user_id, session_id)
        user_message = _opening_message(message, preface, None)
        try:
            result = self.graph.invoke({"messages": [user_message]}, config)
        except Exception as e:  # noqa: BLE001
            # Any failure of the turn becomes the reply, so the caller can go on.
            logger.error("Error during agent execution: %s", e)
            return f"System Error: {e}"

        reply = result["messages"][-1]
        if is_refusal(reply):
            return REFUSAL_TEXT
        return reply.text

    def stream_message(
        self,
        message: str,
        user_id: str = "user_default",
        session_id: str = "session_default",
        message_id: str | None = None,
        preface: str = "",
    ) -> Iterator[AgentEvent]:
        """Runs one turn like `send_message`, yielding its steps as they happen.

        Claude's reply arrives as "text" pieces while it is written, with a
        "tool_call" and "tool_result" pair for each tool it uses. `message_id`
        sets the id of the stored user message, so a caller can find the turn
        again in `history`; one from `autopilot_message_id` marks the turn as
        the autopilot's, which leaves the plant's tick to its caller
        (`closed_loop_tick`). `preface` is text the person didn't write, which
        Claude reads ahead of `message`: `agent/autopilot.py`'s `handover`.
        """
        config = self._config(user_id, session_id)
        user_message = _opening_message(message, preface, message_id)
        compactions_seen: set[tuple[Any, ...]] = set()
        try:
            for mode, data in self.graph.stream(
                {"messages": [user_message]},
                config,
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":
                    # Claude's reply, token by token as it is generated.
                    chunk, metadata = data
                    yield from _chunk_events(chunk, metadata, compactions_seen)
                else:
                    # Each node's finished output: tool calls and their results.
                    yield from _update_events(data)
        except Exception as e:  # noqa: BLE001
            # Any failure of the turn becomes an "error" event, so the caller can go on.
            logger.error("Error during agent execution: %s", e)
            yield AgentEvent("error", text=str(e))

    def history(
        self, user_id: str = "user_default", session_id: str = "session_default"
    ) -> list[BaseMessage]:
        """The session's conversation so far: user, assistant and tool messages."""
        snapshot = self.graph.get_state(self._config(user_id, session_id))
        return list(snapshot.values.get("messages", []))

    def turns(
        self, user_id: str = "user_default", session_id: str = "session_default"
    ) -> list[Turn]:
        """The session's conversation so far, one plain `Turn` per turn."""
        turns: list[Turn] = []
        for message in self.history(user_id, session_id):
            if isinstance(message, HumanMessage):
                turns.append(_opened_turn(message))
            elif turns:
                turns[-1].events.extend(_stored_events(message))
        return turns

    def end_session(
        self, user_id: str = "user_default", session_id: str = "session_default"
    ) -> None:
        """Drop a session's conversation from memory: it has no `history` or `turns` any more."""
        config = self._config(user_id, session_id)
        self.checkpointer.delete_thread(config["configurable"]["thread_id"])
