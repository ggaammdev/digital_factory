"""Closed-loop control, one tick at a time, with a fallback to a benchmark rule.

On autopilot Claude runs the plant on its own, one turn per tick, each turn
started by the autopilot's standing message. A turn can fail (the API is
overloaded, say) or be refused, and either way the clock stays where it was.
Closed-loop control then falls back to the plant's existing control logic,
here a benchmark rule: the rule decides on the plant as the failed turn left
it, its actions are applied and recorded in mode `fallback`, and the plant
ticks, so the plant keeps going. The agent's next message starts by saying how
many ticks the rule ran. Once the rule has run FALLBACK_LIMIT ticks in a row,
the agent is taken to be failing for good and the run stops.

`closed_loop_tick` runs one tick, `ClosedLoop` carries what a run keeps from
one tick to the next, and `closed_loop_stop_reason` says when the run must
stop. The command line, the chat UI and the evaluation harness all run
closed-loop control through them.
"""

from collections.abc import Iterator
from dataclasses import dataclass

from digital_factory.v1.agent.control import (
    AgentEvent,
    FactoryAgent,
    autopilot_message_id,
    autopilot_prompt,
)
from digital_factory.v1.plant.config import plural
from digital_factory.v1.policies.base import Policy, rule_tick
from digital_factory.v1.policies.rules import POLICIES

DEFAULT_FALLBACK = "match_forecast"
# The names `fallback_rule` takes: a benchmark rule's, or "none" for no fallback.
FALLBACK_CHOICES = (*POLICIES, "none")
FALLBACK_LIMIT = 3  # fallback ticks in a row that stop the run
FALLBACK_STOP_REASON = f"the agent failed {FALLBACK_LIMIT} ticks in a row"
FAILED_TURN_NOTE = "The turn failed: "  # starts the note of a failed turn's decision row


def fallback_rule(name: str) -> Policy | None:
    """The fallback rule called `name` (one of FALLBACK_CHOICES), or None for "none"."""
    return None if name == "none" else POLICIES[name]


def fallback_note(ticks: int) -> str:
    """What starts the agent's next message after `ticks` fallback ticks in a row."""
    return f"The fallback rule ran the last {plural(ticks, 'tick')} because your turn failed."


@dataclass
class ClosedLoop:
    """One run of closed-loop control: its conversation, and what it carries from tick to tick."""

    session_id: str = "session_default"
    user_id: str = "user_default"
    agent_ticks: int = 0  # ticks the agent ran: its turns that moved the clock
    fallback_ticks: int = 0  # ticks the fallback rule ran
    in_a_row: int = 0  # fallback ticks since the agent's last completed turn

    def prompt(self, step: int, total: int) -> str:
        """The message that starts tick `step` of `total`: the autopilot's standing message,
        after `fallback_note` if the fallback rule ran the ticks just before."""
        message = autopilot_prompt(step, total)
        return f"{fallback_note(self.in_a_row)} {message}" if self.in_a_row else message


def closed_loop_tick(
    agent: FactoryAgent,
    step: int,
    total: int,
    fallback: Policy | None,
    loop: ClosedLoop,
    message_id: str | None = None,
) -> Iterator[AgentEvent]:
    """Tick `step` of `total` in closed-loop control: the agent's turn, yielding its events,
    then, if the turn failed or was refused, the fallback rule's tick.

    The turn starts with `loop.prompt(step, total)`, sent in the loop's
    session with `message_id` (a new autopilot id if None). If it fails or is
    refused and `fallback` is set, the failed turn's reads and actions are
    recorded; then the rule decides on the current snapshot, its actions are
    applied and recorded (`who` = "rule:<name>", mode fallback, no prompt),
    the plant ticks, and a last event, of kind "fallback", carries the rule's
    note. With no fallback rule a failed turn leaves the clock where it was.
    """
    events = []
    for event in agent.stream_message(
        loop.prompt(step, total),
        user_id=loop.user_id,
        session_id=loop.session_id,
        message_id=message_id or autopilot_message_id(),
    ):
        events.append(event)
        yield event
    failure = turn_failure(events)
    if failure is None:
        loop.agent_ticks += 1
        loop.in_a_row = 0
    elif fallback is not None:
        yield _fall_back(agent, fallback, loop, failure)


def turn_failure(events: list[AgentEvent]) -> str | None:
    """Why the turn failed (its error, or Claude's refusal), or None if it was completed."""
    return next((e.text for e in events if e.kind in ("error", "refusal")), None)


def _fall_back(agent: FactoryAgent, fallback: Policy, loop: ClosedLoop, failure: str) -> AgentEvent:
    """The fallback rule runs the tick of the turn that failed; returns the event that says so."""
    agent.record_unfinished_turn(
        FAILED_TURN_NOTE + failure, user_id=loop.user_id, session_id=loop.session_id
    )
    decision = rule_tick(agent.tools.plant, fallback, agent.decisions, mode="fallback")
    loop.fallback_ticks += 1
    loop.in_a_row += 1
    return AgentEvent("fallback", text=decision.note)


def closed_loop_stop_reason(
    agent: FactoryAgent, loop: ClosedLoop, events: list[AgentEvent]
) -> str | None:
    """Why closed-loop control should stop after a tick with these events, or None.

    Once the fallback rule has run FALLBACK_LIMIT ticks in a row, the agent is
    taken to be failing for good. Otherwise the autopilot's stop rule
    (`FactoryAgent.autopilot_stop_reason`): a failed or refused turn whose
    tick no fallback rule ran, or a plant that can do nothing more.
    """
    if loop.in_a_row >= FALLBACK_LIMIT:
        return FALLBACK_STOP_REASON
    return agent.autopilot_stop_reason(events)
