"""The control logic (the "Brain") of Digital Factory.

A LangGraph tool-calling loop driven by Claude. Each turn is one decision
cycle: Claude reads the plant's state, acts on it, and the plant moves on.

    START -> begin_turn -> agent -> tools -> agent -> ... -> advance_clock -> END

`begin_turn` notes the plant's state as the turn starts. The `agent` node asks
Claude what to do next; if it answered with tool calls, the `tools` node runs
them against the factory and loops back. Once Claude answers in plain text
its turn is over: `advance_clock` records the decision in the decision log, if
the agent has one, and moves the factory on by one tick. A turn that fails
before then, or that Claude refuses, ends there: nothing is recorded yet and
the clock stays where it was. The plant, reached through its interface
(`Plant`), stays the single source of truth: the graph state only carries the
conversation, checkpointed per session.

The loop runs in two modes. In supervised mode a person's message starts each
turn. In closed-loop control (the autopilot, below) a standing message does,
and Claude runs the factory on its own; when a turn fails, a benchmark rule
runs that tick instead (the fallback, `agent/autopilot.py`). In shadow mode,
which the evaluation harness runs, a standing message of its own
(`shadow_prompt`) starts each turn, and the plant Claude is given applies no
action: another controller runs the real plant, and the decisions are
recorded in mode `shadow`.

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
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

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
from langgraph.prebuilt import ToolNode, tools_condition

from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.agent.usage import USAGE_AT_START, RequestUsage, request_usage
from digital_factory.v1.decision_log import DecisionLog, DecisionRecord
from digital_factory.v1.plant.config import MachineConfig
from digital_factory.v1.plant.interface import MachineView, Plant

# Override with the DIGITAL_FACTORY_MODEL environment variable (e.g. claude-sonnet-5-5).
DEFAULT_MODEL = "claude-opus-5-5"

REFUSAL_TEXT = "The model declined to answer this request."

# Summarize the session once a request reaches this many input tokens. The
# API's default; it accepts 50,000 at the lowest.
COMPACTION_TRIGGER_TOKENS = 150_000
COMPACTION_BETA = "compact-2026-01-12"

CACHE = {"type": "ephemeral"}

# The system instruction's template sits next to this module. The plant's
# rules, in words, take the place of RULES_PLACEHOLDER, and each placeholder
# of MACHINE_WORDS reads as written for a plant with several machines, or in
# the singular for a plant with one.
SYSTEM_INSTRUCTION_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "system_instruction.txt"
)
RULES_PLACEHOLDER = "{rules}"
MACHINE_WORDS = {
    "{its machines}": ("its machine", "its machines"),
    "{the machines before they fail}": (
        "the machine before it fails",
        "the machines before they fail",
    ),
}

logger = logging.getLogger(__name__)


def load_system_instruction(plant: Plant, path: str = SYSTEM_INSTRUCTION_PATH) -> str:
    """The system instruction Claude reads for `plant`: the template next to this module, with
    the plant's rules in words (`Plant.rules_text()`) and the words for its machines, one or
    several, filled in."""
    try:
        with open(path, "r") as f:
            template = f.read()
    except FileNotFoundError:
        print(f"Error: System instruction file not found at {path}")
        return "You are a helpful factory manager."
    several = len(plant.config.machines) > 1
    for placeholder, words in MACHINE_WORDS.items():
        template = template.replace(placeholder, words[several])
    return template.replace(RULES_PLACEHOLDER, plant.rules_text())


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
        max_tokens=16000,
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


def has_compaction(message: BaseMessage) -> bool:
    """Whether this reply starts with a summary of the earlier conversation."""
    return isinstance(message.content, list) and any(
        isinstance(block, dict) and block.get("type") == "compaction" for block in message.content
    )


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
      "fallback"    after a failed or refused turn, the fallback rule ran the
                    tick (`text`: its note); only closed-loop control
                    (`agent/autopilot.py`) reports it
    """

    kind: str
    text: str = ""
    tool_call_id: str = ""
    tool_name: str = ""
    tool_args: Dict[str, Any] = field(default_factory=dict)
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
    event.
    """

    prompt: str
    message_id: str
    autopilot: bool
    events: List[AgentEvent] = field(default_factory=list)


def is_refusal(message: BaseMessage) -> bool:
    return message.response_metadata.get("stop_reason") == "refusal"


def _tool_call_event(call: ToolCall) -> AgentEvent:
    return AgentEvent(
        "tool_call",
        tool_call_id=call["id"],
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
    chunk: BaseMessage, metadata: Dict[str, Any], compactions_seen: set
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


def _update_events(updates: Dict[str, Any]) -> Iterator[AgentEvent]:
    """The events of each node's finished output: tool calls and their results."""
    for update in updates.values():
        for msg in (update or {}).get("messages", []):
            if isinstance(msg, AIMessage):
                if is_refusal(msg):
                    yield AgentEvent("refusal", text=REFUSAL_TEXT)
                for call in msg.tool_calls:
                    yield _tool_call_event(call)
            elif isinstance(msg, ToolMessage):
                yield _tool_result_event(msg)


def _stored_events(message: BaseMessage) -> List[AgentEvent]:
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


# --- Autopilot: closed-loop control ----------------------------------------------
#
# On autopilot the loop is closed: Claude runs the factory on its own, one turn
# per tick, with no person deciding. Each turn starts with a short standing
# message instead of a person's; the system instruction says what such a turn
# asks for, and Claude's one-sentence reply to each is that tick's note in the
# decision log.
# One tick of it, with the fallback rule for a failed turn, is
# `agent/autopilot.py`'s `closed_loop_tick`; its callers (the chat UI, the CLI
# and the evaluation harness) loop over the ticks and decide when to stop.

AUTOPILOT_ID_PREFIX = "autopilot-"


def autopilot_prompt(step: int, total: int) -> str:
    """The message that starts tick `step` of an autopilot run of `total` ticks."""
    return f"Autopilot ({step} of {total}): manage the factory for this tick."


def shadow_prompt(step: int, total: int) -> str:
    """The message that starts tick `step` of a run of `total` ticks in shadow mode.

    Another controller runs the plant; the agent's actions are recorded, not
    applied. Like the autopilot's, the message is sent with an id from
    `autopilot_message_id`.
    """
    return f"Autopilot, shadow mode ({step} of {total}): decide for this tick."


def autopilot_message_id() -> str:
    """An id for an autopilot message, so it can be told apart from a person's."""
    return f"{AUTOPILOT_ID_PREFIX}{uuid.uuid4()}"


def is_autopilot(message: BaseMessage) -> bool:
    """Whether this message was sent by the autopilot rather than a person."""
    return isinstance(message, HumanMessage) and (message.id or "").startswith(AUTOPILOT_ID_PREFIX)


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


def _stalled_reason(plant: Plant) -> Optional[str]:
    """Why no money can come into the plant any more, or None if it still can.

    That is when nothing is in stock, no job in production can finish, and no
    job can start on any machine. A job can't finish while its machine is
    broken down with no cash to repair it. No job can start on a machine that
    is broken down or worn out with no cash to repair it, or with no cash for
    the materials of anything it makes.
    """
    snapshot, config = plant.snapshot(), plant.config
    if any(snapshot.stock.values()):
        return None
    machines = {machine.name: machine for machine in config.machines}
    views = {view.name: view for view in snapshot.machines}
    if any(
        not views[job.machine].broken or snapshot.cash >= machines[job.machine].repair_cost
        for job in snapshot.jobs
    ):
        return None
    unit_costs = {product.name: product.unit_cost for product in config.products}
    stalls = {
        _machine_stall(machine, views[machine.name], snapshot.cash, unit_costs)
        for machine in config.machines
    }
    if None in stalls:
        return None
    return _stall_words(stalls, len(config.machines))


def _machine_stall(
    machine: MachineConfig, view: MachineView, cash: float, unit_costs: Dict[str, float]
) -> Optional[str]:
    """Why no job can start on a machine: "broken" or "worn" (and no cash to repair it), "cash"
    (none for the materials of anything it makes), or None if one can."""
    if view.broken and cash < machine.repair_cost:
        return "broken"
    if view.health < min(machine.wear_per_unit.values()) and cash < machine.repair_cost:
        return "worn"
    if cash < min(unit_costs[product] for product in machine.products):
        return "cash"
    return None


def _stall_words(stalls: set[str | None], machines: int) -> str:
    """The stop reason for these stalls of a plant's machines, in words."""
    if stalls == {"cash"}:
        return "there isn't enough cash to start another job"
    state = " or ".join(
        words for kind, words in (("worn", "worn out"), ("broken", "broken down")) if kind in stalls
    )
    if machines == 1:
        return f"the machine is {state} and there isn't enough cash to repair it"
    if "cash" not in stalls:
        return f"the machines are {state} and there isn't enough cash to repair them"
    return f"the machines are {state} or there isn't enough cash for their materials"


class FactoryAgent:
    """Controls the factory through the 8 plant tools, with Claude deciding."""

    def __init__(
        self,
        tools: PlantTools,
        system_instruction: str,
        llm: Optional[BaseChatModel] = None,
        decisions: Optional[DecisionLog] = None,
    ):
        self.tools = tools
        self.system_instruction = system_instruction
        self.decisions = decisions  # None: the agent's decisions aren't stored
        # Whether a turn has begun and not yet been recorded: a failed turn's
        # reads and actions carry over into the next recorded decision.
        self._turn_open = False
        # The tokens of each request to Claude, and of each compaction, in order.
        self.usage: List[RequestUsage] = []

        # The PlantTools functions become LangChain tools: the argument schema
        # comes from each function's signature and docstring, the description
        # from the tools' descriptions of this plant.
        self.lc_tools = [
            StructuredTool.from_function(
                func, name=name, description=tools.descriptions[name], parse_docstring=True
            )
            for name, func in tools.functions().items()
        ]

        if llm is None:
            model = os.environ.get("DIGITAL_FACTORY_MODEL", DEFAULT_MODEL)
            # Credentials are resolved by the Anthropic SDK (ANTHROPIC_API_KEY,
            # or an `ant auth login` profile) on the first request.
            llm = make_claude(model)
            logger.info("FactoryAgent using %s via LangGraph.", model)
        self.model_name = getattr(llm, "model", type(llm).__name__)
        self.llm = llm.bind_tools(self.lc_tools)

        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(MessagesState)
        builder.add_node("begin_turn", self._begin_turn)
        builder.add_node("agent", self._call_model)
        builder.add_node("tools", ToolNode(self.lc_tools, handle_tool_errors=_report_tool_error))
        builder.add_node("advance_clock", self._advance_clock)
        builder.add_edge(START, "begin_turn")
        builder.add_edge("begin_turn", "agent")
        # Claude asked for tool calls -> run them; otherwise its turn is over
        # and the factory moves on by one tick, unless Claude refused: a
        # refused turn ends like a failed one, with the clock where it was.
        builder.add_conditional_edges(
            "agent",
            _after_reply,
            {"tools": "tools", "advance_clock": "advance_clock", END: END},
        )
        builder.add_edge("tools", "agent")
        builder.add_edge("advance_clock", END)
        # The checkpointer is the session memory: one conversation per thread.
        return builder.compile(checkpointer=InMemorySaver())

    def _model_input(self, state: MessagesState) -> List[BaseMessage]:
        # The system instruction is prepended on every call rather than stored
        # in the session, so the checkpointed history is only ever appended to.
        # Its cache breakpoint covers the tools and system prompt, which never
        # change, so they stay cached even when the conversation's entry moves.
        system = SystemMessage(
            [{"type": "text", "text": self.system_instruction, "cache_control": CACHE}]
        )
        return [system, *state["messages"]]

    def _call_model(self, state: MessagesState) -> dict:
        reply = self.llm.invoke(self._model_input(state))
        for step in request_usage(reply):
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
        if has_compaction(reply):
            logger.info("Earlier conversation was summarized (server-side compaction).")
        return {"messages": [reply]}

    def _begin_turn(self, state: MessagesState) -> dict:
        # The decision records the state the turn started from, and what the
        # turn read and did from here on. After a failed or refused turn the
        # clock hasn't moved, and what that turn did (its actions may have been
        # applied) stays in the record of the turn that follows, unless it was
        # recorded on its own (`record_unfinished_turn`).
        if not self._turn_open:
            self.tools.begin_turn()
            self._turn_open = True
        return {}

    def _advance_clock(self, state: MessagesState) -> dict:
        # The turn is over: record the decision just before the clock moves.
        # One tick per completed turn: running jobs progress, finished jobs
        # pay out, and the plant logs its state to its history, if it keeps one.
        self._record_decision(state["messages"], state["messages"][-1].text)
        self.tools.plant.tick()
        return {}

    def record_unfinished_turn(
        self, note: str, user_id: str = "user_default", session_id: str = "session_default"
    ) -> None:
        """Record a turn that failed and won't be followed by another at its tick: the last of a
        run, or one whose tick the fallback rule runs.

        Its actions may have changed the plant, so they belong in the decision
        log even though the clock didn't move. Does nothing if no turn is open.
        """
        if self._turn_open:
            self._record_decision(self.history(user_id, session_id), note)

    def _record_decision(self, messages: List[BaseMessage], note: str) -> None:
        """Store the turn that just ended in the decision log, if the agent has one."""
        self._turn_open = False
        if self.decisions is None:
            return
        start = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        turn = self.tools.turn
        self.decisions.record(
            DecisionRecord(
                who=f"agent:{self.model_name}",
                mode=self._mode(start),
                snapshot=turn.snapshot,
                note=note,
                prompt=start.text if start is not None else None,
                forecast=turn.forecast,
                reads=turn.reads,
                actions=turn.actions,
            )
        )

    def _mode(self, start: BaseMessage | None) -> str:
        """The decision's mode, from the plant and the message that started the turn."""
        if not self.tools.plant.applies_actions:
            return "shadow"
        return "closed-loop" if is_autopilot(start) else "supervised"

    @staticmethod
    def _config(user_id: str, session_id: str) -> dict:
        return {"configurable": {"thread_id": f"{user_id}:{session_id}"}}

    def send_message(
        self,
        message: str,
        user_id: str = "user_default",
        session_id: str = "session_default",
    ) -> str:
        """Sends a message to the agent and returns its final text response."""
        config = self._config(user_id, session_id)
        try:
            result = self.graph.invoke({"messages": [HumanMessage(message)]}, config)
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
        message_id: Optional[str] = None,
    ) -> Iterator[AgentEvent]:
        """Runs one turn like `send_message`, yielding its steps as they happen.

        Claude's reply arrives as "text" pieces while it is written, with a
        "tool_call" and "tool_result" pair for each tool it uses. `message_id`
        sets the id of the stored user message, so a caller can find the turn
        again in `history`.
        """
        config = self._config(user_id, session_id)
        user_message = HumanMessage(message, id=message_id)
        compactions_seen = set()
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

    def autopilot_stop_reason(self, events: List[AgentEvent]) -> Optional[str]:
        """Why the autopilot should stop after a tick with these events, or None.

        The run then ends and control returns to the person.

        A failed or refused turn would most likely go the same way on the next
        tick, at the same cost, so it ends the run, unless the fallback rule
        ran the tick instead (a "fallback" event): closed-loop control then
        goes on (`agent/autopilot.py` stops it once the agent keeps failing).
        And once nothing is in stock, no job in production can finish (a
        broken-down machine's jobs wait for a repair) and no job can start, no
        money can come in: later ticks would only add running costs, and spend
        tokens.
        """
        if not any(e.kind == "fallback" for e in events):
            if any(e.kind == "error" for e in events):
                return "the turn failed"
            if any(e.kind == "refusal" for e in events):
                return "Claude declined the request"
        return _stalled_reason(self.tools.plant)

    def history(
        self, user_id: str = "user_default", session_id: str = "session_default"
    ) -> List[BaseMessage]:
        """The session's conversation so far: user, assistant and tool messages."""
        snapshot = self.graph.get_state(self._config(user_id, session_id))
        return list(snapshot.values.get("messages", []))

    def turns(
        self, user_id: str = "user_default", session_id: str = "session_default"
    ) -> List[Turn]:
        """The session's conversation so far, one plain `Turn` per turn."""
        turns: List[Turn] = []
        for message in self.history(user_id, session_id):
            if isinstance(message, HumanMessage):
                turns.append(Turn(message.text, message.id or "", is_autopilot(message)))
            elif turns:
                turns[-1].events.extend(_stored_events(message))
        return turns
