"""Claude in conversation, calling tools: what its review of the schedule (`agent/control.py`) and
the operator in the chat (`agent/operator.py`) share.

`Conversation` is a LangGraph loop around Claude, one turn at a time:

    START -> begin_turn -> agent -> tools -> agent -> ... -> end_turn -> END

A message starts a turn. The `agent` node asks Claude what to do next; if it
answered with tool calls, the `tools` node runs them, one after another, and
loops back. Once Claude answers in plain text its turn is over. What happens
before and after that is up to the subclass (`_begin_turn`, `_end_turn`). The
graph's state carries the conversation only, checkpointed per session: the
plant is reached through the tools and stays the single source of truth.

A turn fails when a request does, when the API cuts a reply off (CUT_OFF), and
when it reaches MAX_REQUESTS_PER_TURN. A turn that failed, or that Claude
refused, ends there, without `end_turn`. What its tools changed before that
stands. Of a reply that was cut off or refused nothing is carried out, and
nothing is sent back to Claude, so no tool call is left without its result and
the conversation can go on with the next message.

The history is only ever appended to, never edited: the prompt cache depends on
it (`agent/claude.py`).
"""

import logging
import os
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import takewhile
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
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

from digital_factory.agent.claude import (
    CACHE,
    CUT_OFF,
    DEFAULT_MODEL,
    failure_text,
    make_claude,
)
from digital_factory.agent.tools import ScheduleTools
from digital_factory.agent.usage import RequestUsage, is_reported, request_usage
from digital_factory.plant.interface import Plant

REFUSAL_TEXT = "The model declined to answer this request."
FAILED_TURN_NOTE = "The turn failed: "  # starts the note of a failed turn in its decision row

# A turn takes a few requests. One that reaches this many isn't coming to an end.
MAX_REQUESTS_PER_TURN = 50

# Where the plant's rules, in words, go in a system instruction's template.
RULES_PLACEHOLDER = "{rules}"

# How the id of a message sent by the autopilot rather than a person starts.
AUTOPILOT_ID_PREFIX = "autopilot-"

logger = logging.getLogger(__name__)


def load_instruction(template: Path, plant: Plant) -> str:
    """The system instruction Claude reads for `plant`: the file `template` with the plant's
    rules in words (`Plant.rules_text()`) filled in."""
    text = template.read_text(encoding="utf-8").strip()
    return text.replace(RULES_PLACEHOLDER, plant.rules_text())


# --- A turn, as events ---


@dataclass
class AgentEvent:
    """One step of a turn, as `stream_message` reports it.

    kind is one of:
      "text"        a piece of Claude's reply (`text`)
      "tool_call"   Claude called a tool (`tool_call_id`, `tool_name`, `tool_args`)
      "tool_result" that tool's result (`tool_call_id`, `tool_name`, `text`, `is_error`)
      "refusal"     Claude declined the request (`text`)
      "compaction"  the earlier conversation was summarized to make room
      "error"       the turn failed (`text`)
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
    """One turn of a session, as plain data: what a user interface shows of it.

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


def opening_message(message: str, preface: str, message_id: str | None = None) -> HumanMessage:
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


def started_by(messages: Sequence[BaseMessage]) -> HumanMessage | None:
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


# --- The conversation ---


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
    """Where a turn goes after Claude's reply: to the tools it called; to `end_turn` once it
    answered in plain text; or, for a refused reply, straight to the end."""
    if is_refusal(state["messages"][-1]):
        return END
    return "tools" if tools_condition(state) == "tools" else "end_turn"


class Conversation:
    """Claude, with `tools` to call and the system instruction in the file `instruction`. It holds
    one conversation for each session.

    `llm` is the chat model; without one, a Claude model is made: `model`, or
    else the DIGITAL_FACTORY_MODEL environment variable's or DEFAULT_MODEL.
    `usage` holds the tokens of every request so far, and
    `unreported_requests` counts those whose tokens the API didn't report in
    full. A request that fails is in neither: its tokens can't be known.

    `before_request`, if set, is called before each request to Claude. What it
    raises ends the turn as a failed one, with the request unsent: the budget
    guard of a paid run stops a turn this way.
    """

    tools: ScheduleTools

    def __init__(
        self,
        tools: ScheduleTools,
        instruction: Path,
        llm: BaseChatModel | None = None,
        model: str | None = None,
    ) -> None:
        self.tools = tools
        self.system_instruction = load_instruction(instruction, tools.plant)
        # The tokens of each request to Claude, and of each compaction, in order.
        self.usage: list[RequestUsage] = []
        self.unreported_requests = 0
        self.before_request: Callable[[], None] | None = None

        # The tools' functions become LangChain tools: the argument schema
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
        logger.info("%s using %s via LangGraph.", type(self).__name__, self.model_name)
        self.llm = llm.bind_tools(self.lc_tools)

        # The session memory: one conversation per thread.
        self.checkpointer = InMemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self) -> CompiledStateGraph:
        builder = StateGraph(MessagesState)
        builder.add_node("begin_turn", self._begin_turn)
        builder.add_node("agent", self._call_model)
        builder.add_node("tools", ToolNode(self.lc_tools, handle_tool_errors=_report_tool_error))
        builder.add_node("end_turn", self._end_turn)
        builder.add_edge(START, "begin_turn")
        builder.add_edge("begin_turn", "agent")
        # Claude asked for tool calls -> run them; otherwise its turn is over,
        # unless Claude refused: a refused turn ends like a failed one.
        builder.add_conditional_edges(
            "agent", _after_reply, {"tools": "tools", "end_turn": "end_turn", END: END}
        )
        builder.add_edge("tools", "agent")
        builder.add_edge("end_turn", END)
        return builder.compile(checkpointer=self.checkpointer)

    # --- The nodes ---

    def _begin_turn(self, state: MessagesState) -> dict[str, Any]:
        """What comes before Claude's turn, for a subclass to say. What it raises fails the turn."""
        return {}

    def _end_turn(self, state: MessagesState) -> dict[str, Any]:
        """What comes after a turn that Claude completed, for a subclass to say."""
        return {}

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

    def _stream(self, opening: HumanMessage, user_id: str, session_id: str) -> Iterator[AgentEvent]:
        """Runs the turn that the message `opening` starts, yielding its steps as they happen.

        Claude's reply arrives as "text" pieces while it is written, with a
        "tool_call" and "tool_result" pair for each tool it uses. Iterate to
        the end: a turn left halfway may leave a tool call without its result,
        and then every later request of its conversation fails.
        """
        config = self._config(user_id, session_id)
        compactions_seen: set[tuple[Any, ...]] = set()
        try:
            for mode, data in self.graph.stream(
                {"messages": [opening]},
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
            yield AgentEvent("error", text=failure_text(e))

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
