"""Claude as the operator: the chat in which a person asks about the plant and has it changed.

A planner runs the plant through the control loop (`policies/loop.py`), and
Claude takes no part in a tick. A turn is a conversation's
(`agent/conversation.py`): the person's words start it, Claude looks things up
and carries out what they ask with its tools (`agent/operator_tools.py`), and
replies. No turn moves the clock. The autopilot that Claude may set runs once
the turn is over, when whoever drives the loop calls its `step`.

Between two messages the plant may have moved on, so a line from the app goes
ahead of the person's words (`Operator._preface`): the tick the plant is at, how
far that is from their last message, and what the autopilot has left.

When a turn fails, the plant doesn't notice. What Claude changed before the
failure stands: a moved job is locked, which the person can see and undo.

All of Claude's turns at one tick share a row in the decision log, written again
after each of them: their prompts, reads, changes and replies, in order, the
state when the first one began, and the settings in force after the last.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.graph import MessagesState

from digital_factory.agent.conversation import (
    FAILED_TURN_NOTE,
    AgentEvent,
    Conversation,
    is_refusal,
    opening_message,
    started_by,
)
from digital_factory.agent.operator_tools import OperatorTools
from digital_factory.decision_log import DecisionLog, DecisionRecord
from digital_factory.plant.config import plural
from digital_factory.policies.loop import ControlLoop

# The system instruction's template, next to this module.
OPERATOR_INSTRUCTION_PATH = Path(__file__).with_name("operator_instruction.txt")

# How the line the app puts ahead of a person's words starts.
FROM_APP = "[From the app, not the person]"
# What that line adds when the turn before got no reply.
AFTER_A_FAILURE = (
    "Your last turn failed and the person saw an error: what you had changed stands, and the rest "
    "is only to be done if they ask again."
)
# Where a person's message, as the conversation keeps it, has the plant's tick when it was sent.
# Claude isn't sent it.
TICK = "tick"


@dataclass
class _Exchange:
    """One of Claude's turns at a tick, for the decision log."""

    prompt: str  # the person's words
    note: str = "The turn was broken off."  # Claude's reply once there is one, or why there is none


class Operator(Conversation):
    """Claude in the chat of a control loop, with `tools` on that `loop`.

    Make one for each loop, and use it from the thread that owns the loop. It
    holds a conversation for each session. `decisions`, if given, gets a row of
    Claude's for each tick with a turn. `llm` and `model` choose the chat model
    (`Conversation`).
    """

    tools: OperatorTools

    def __init__(
        self,
        loop: ControlLoop,
        decisions: DecisionLog | None = None,
        llm: BaseChatModel | None = None,
        model: str | None = None,
    ) -> None:
        super().__init__(OperatorTools(loop), OPERATOR_INSTRUCTION_PATH, llm, model)
        self.loop = loop
        self.decisions = decisions
        self._exchanges: list[_Exchange] = []  # those at the tick of `tools.turn`

    # --- Messages ---

    def stream_message(
        self, message: str, user_id: str = "user_default", session_id: str = "session_default"
    ) -> Iterator[AgentEvent]:
        """Runs the turn that a person's message starts, yielding its steps as they happen.

        A failure of the turn is an "error" event, and the conversation can go
        on with the next message. Iterate to the end (`Conversation._stream`):
        the turn is in the decision log then.
        """
        tick = self.loop.plant.snapshot().tick
        opening = opening_message(message, self._preface(tick, self.history(user_id, session_id)))
        opening.additional_kwargs[TICK] = tick
        exchange = self._begin(message)
        try:
            for event in self._stream(opening, user_id, session_id):
                if event.kind in ("error", "refusal"):
                    exchange.note = f"{FAILED_TURN_NOTE}{event.text}"
                yield event
        finally:
            self._record()

    def send_message(
        self, message: str, user_id: str = "user_default", session_id: str = "session_default"
    ) -> str:
        """Runs a turn like `stream_message` and returns Claude's reply, or what failed."""
        events = list(self.stream_message(message, user_id, session_id))
        if events and events[-1].kind == "error":  # an empty reply has no event
            return f"System Error: {events[-1].text}"
        return self.turns(user_id, session_id)[-1].events[-1].text

    def _preface(self, tick: int, history: Sequence[BaseMessage]) -> str:
        """What the app tells Claude ahead of a message sent at `tick`, after the conversation in
        `history`."""
        left = self.loop.remaining
        autopilot = (
            f"The autopilot has {plural(left, 'tick')} left to run."
            if left
            else "The autopilot isn't running."
        )
        line = f"{FROM_APP} The plant is {_moved_on(tick, history)}. {autopilot}"
        return f"{line} {AFTER_A_FAILURE}" if _unanswered(history) else line

    # --- The decision log ---

    def _begin(self, message: str) -> _Exchange:
        """Start noting a turn, with those before it at the same tick."""
        earlier = self.tools.turn
        self.tools.begin_turn()
        if self.tools.turn is not earlier:
            self._exchanges = []
        self._exchanges.append(_Exchange(message))
        return self._exchanges[-1]

    def _end_turn(self, state: MessagesState) -> dict[str, Any]:
        self._exchanges[-1].note = state["messages"][-1].text
        return {}

    def _record(self) -> None:
        """Write the tick's row in the decision log, if there is one, over the one written after
        the turn before."""
        if self.decisions is None:
            return
        turn = self.tools.turn
        self.decisions.record(
            DecisionRecord(
                who=f"agent:{self.model_name}",
                mode="supervised",
                tick=turn.snapshot.tick,
                state=turn.state,
                prompt=_in_order([exchange.prompt for exchange in self._exchanges]),
                reads=turn.reads,
                actions=turn.actions,
                settings=self.tools.settings,
                note=_in_order([exchange.note for exchange in self._exchanges]),
            )
        )


def _moved_on(tick: int, history: Sequence[BaseMessage]) -> str:
    """Where the plant is, seen from the last message of the conversation, if there is one."""
    last = started_by(history)
    if last is None:
        return f"at tick {tick}"
    worked = tick - last.additional_kwargs[TICK]
    if not worked:
        return f"still at tick {tick}"
    return f"at tick {tick}, {plural(worked, 'tick')} on from the person's last message"


def _unanswered(history: Sequence[BaseMessage]) -> bool:
    """Whether the conversation's last turn failed or was refused: it doesn't end with a reply. An
    empty one is a reply too, such as after a change that says enough."""
    if not history:
        return False
    last = history[-1]
    return not isinstance(last, AIMessage) or bool(last.tool_calls) or is_refusal(last)


def _in_order(texts: Sequence[str]) -> str:
    """The prompts or notes of a tick's turns as one text, numbered when there are several, so
    that each note can be matched to its prompt."""
    if len(texts) == 1:
        return texts[0]
    return "\n".join(f"({number}) {text}" for number, text in enumerate(texts, 1))
