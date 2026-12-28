"""The control logic (the "Brain") of Digital Factory: Claude reviews the plant's schedule.

A conversation with Claude, which calls tools (`agent/conversation.py`), in
which each turn is one tick of the plant: the planner schedules it, Claude
reviews the schedule and may change it, and the plant moves on.

A turn begins with the planner's part of the tick (`planner_tick`), and the
state that leaves is noted. Once Claude has replied, the decision is recorded
in the decision log, if the agent has one, and the plant moves on by one tick,
unless the autopilot started the turn: it does that itself.

When a turn fails, or Claude refuses it, the clock stays where it was, so
another turn may follow at the same tick. The tick is planned once all the
same: the turn that follows reviews the schedule as the failed one left it, and
its row in the decision log holds what both of them read and changed.

The loop runs in three modes, which the decision log records:

- supervised: a person's message starts each turn;
- closed-loop control (the autopilot): a standing message does, which carries
  an id of its own (`autopilot_message_id`), and no person decides. The tick
  belongs to `agent/autopilot.py`, which has it planned before the turn and
  moves the plant on after it, whether or not the turn failed;
- shadow: the plant the agent is given applies no action. The caller does the
  planner's part on the real plant, so the agent has no planner of its own and
  is handed each tick's plan (`FactoryAgent.begin_tick`).
"""

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langgraph.graph import MessagesState

from digital_factory.agent.claude import failure_text
from digital_factory.agent.conversation import (
    REFUSAL_TEXT,
    AgentEvent,
    Conversation,
    is_autopilot,
    is_refusal,
    opening_message,
    started_by,
)
from digital_factory.agent.tools import PlantTools
from digital_factory.decision_log import DecisionLog, DecisionRecord
from digital_factory.plant.interface import Plant
from digital_factory.policies.base import Plan, Planner, PlannerSettings, planner_tick

# The system instruction's template, next to this module.
SYSTEM_INSTRUCTION_PATH = Path(__file__).with_name("system_instruction.txt")

logger = logging.getLogger(__name__)


class FactoryAgent(Conversation):
    """Runs a plant tick by tick: `planner` schedules it, and Claude reviews the schedule through
    the plant's tools (`tools`, a `PlantTools` on `plant` that starts from `settings`).

    With `planner` None the caller does the planner's part of each tick itself
    and hands its plan over with `begin_tick`.

    `decisions`, if given, gets a row from the planner and one from Claude at
    each tick. `llm` and `model` choose the chat model (`Conversation`).
    """

    tools: PlantTools

    def __init__(
        self,
        plant: Plant,
        planner: Planner | None,
        settings: PlannerSettings,
        decisions: DecisionLog | None = None,
        llm: BaseChatModel | None = None,
        model: str | None = None,
    ) -> None:
        super().__init__(PlantTools(plant, settings), SYSTEM_INSTRUCTION_PATH, llm, model)
        self.planner = planner
        self.decisions = decisions
        # The tick planned last, whose reads and changes `tools.turn` collects,
        # and whether some of them are in no decision row yet.
        self._tick: int | None = None
        self._unrecorded = False

    # --- A turn ---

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

    def _end_turn(self, state: MessagesState) -> dict[str, Any]:
        # The turn is over: record the decision, then let the plant work the
        # tick, one per completed turn. The autopilot works its ticks itself.
        messages = state["messages"]
        self._record_decision(messages, messages[-1].text)
        if not is_autopilot(started_by(messages)):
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
        start = started_by(messages)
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

    # --- Messages ---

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
        user_message = opening_message(message, preface)
        try:
            result = self.graph.invoke({"messages": [user_message]}, config)
        except Exception as e:  # noqa: BLE001
            # Any failure of the turn becomes the reply, so the caller can go on.
            logger.error("Error during agent execution: %s", e)
            return f"System Error: {failure_text(e)}"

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

        Iterate to the end (`Conversation._stream`). `message_id` sets the id
        of the stored user message, so a caller can find the turn again in
        `history`; one from `autopilot_message_id` marks the turn as the
        autopilot's, which leaves the plant's tick to its caller
        (`closed_loop_tick`). `preface` is text the person didn't write, which
        Claude reads ahead of `message`: `agent/autopilot.py`'s `handover`.
        """
        yield from self._stream(opening_message(message, preface, message_id), user_id, session_id)
