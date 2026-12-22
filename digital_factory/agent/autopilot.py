"""Closed-loop control, one tick at a time: the planner plans, Claude reviews, the plant works.

On autopilot no person starts the turns. Each tick starts with a standing
message in a new conversation, so what Claude is sent doesn't grow with the
ticks that went before: of those it gets only its last notes, which the
message carries.

A turn can fail (the API is overloaded, say) or be refused. The planner has
scheduled the tick by then, so its schedule stands, with whatever Claude
changed before the failure, and the plant moves on. After FAILURE_LIMIT such
ticks in a row the agent is taken to be failing for good and the run stops.

`closed_loop_tick` runs one tick, `ClosedLoop` carries what a run keeps from
one tick to the next, and `closed_loop_stop_reason` says when the run must
stop. Whoever runs closed-loop control does it through them, and so does
shadow mode (`evaluation/shadow.py`), where the plant the agent is given
applies nothing: the standing message then says that the changes Claude's
notes describe were not applied.

A person may start several runs in a session, and talk to Claude between them.
One `ClosedLoop` serves the whole session: `start_run` readies it for each run,
which carries on the notes of the one before. The person's conversation holds
none of the autopilot's turns, so `handover` gives what Claude must be told of
them, with the person's next message, to answer "what did you do?".

Only Claude's turn may fail this way. The tick is planned before the turn and
worked after it, both here and once each, so an exception of the planner or
the plant reaches the caller as it is.
"""

import uuid
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from textwrap import shorten

from digital_factory.agent.control import AgentEvent, FactoryAgent, Turn, autopilot_message_id
from digital_factory.plant.config import plural

NOTES_KEPT = 5  # how many ticks' notes the next message carries
NOTE_LIMIT = 500  # characters of a note the message carries; the decision log keeps it whole
FAILED_TURN_NOTE = "The turn failed: "  # starts the note of a failed turn's decision row
FAILURE_LIMIT = 3  # failed turns in a row that stop the run
FAILURE_STOP_REASON = f"the agent failed {FAILURE_LIMIT} ticks in a row"


@dataclass(frozen=True)
class Note:
    """What a tick left for the next ones: Claude's reply, or that its turn failed."""

    tick: int  # the plant's tick
    text: str


@dataclass
class ClosedLoop:
    """Closed-loop control in a session: what a run counts, and what it carries from tick to tick
    and to the session's next run (`start_run`).

    The planner's settings aren't here: the agent's tools hold them, with
    Claude's changes (`agent.tools.settings`).

    `last_turn` is the last tick's turn, for a caller that shows it: its
    conversation is dropped once the tick is over. Unlike the turns of
    `FactoryAgent.turns`, a failed one ends with its "error" (or "refusal")
    and "fallback" events.
    """

    user_id: str = "user_default"
    reviewed_ticks: int = 0  # the run's ticks whose turn Claude completed
    failed_turns: int = 0  # the run's ticks whose turn failed or was refused
    failed_in_a_row: int = 0  # failed turns since the last completed one
    notes: deque[Note] = field(default_factory=lambda: deque(maxlen=NOTES_KEPT))
    last_turn: Turn | None = None
    untold_ticks: int = 0  # the ticks run since the last `handover`, over all runs


def start_run(loop: ClosedLoop) -> None:
    """Ready the session's `loop` for another run: its counts start at zero, and its notes stay,
    so that the run's first messages carry the last run's."""
    loop.reviewed_ticks = loop.failed_turns = loop.failed_in_a_row = 0


def review_prompt(
    step: int, total: int, notes: Iterable[Note] = (), *, shadow: bool = False
) -> str:
    """The message that starts tick `step` of `total`: the autopilot's standing message, then
    `notes`, oldest first, each on a line of its own and cut at NOTE_LIMIT characters.

    With `shadow` it says that the tick is in shadow mode, and that the
    changes in the notes were not applied: Claude finds the plant without them.
    """
    who, heading = "Autopilot", "Your last notes, oldest first:"
    if shadow:
        who = "Autopilot, shadow mode"
        heading = "Your last notes, oldest first (the changes in them were not applied):"
    message = f"{who} ({step} of {total}): review this tick's schedule."
    lines = _note_lines(notes)
    return "\n".join([message, "", heading, *lines]) if lines else message


def handover(loop: ClosedLoop) -> str:
    """What the person's conversation must be told of the autopilot: the ticks it ran since the
    last handover, and Claude's last notes on them. Empty when it ran none.

    Send it as the `preface` of the person's next message
    (`FactoryAgent.stream_message`). The conversation keeps it, so this gives
    each tick once: call it only for a message that is being sent.
    """
    ticks, loop.untold_ticks = loop.untold_ticks, 0
    if not ticks:
        return ""
    notes = list(loop.notes)[-ticks:]
    last = notes[-1].tick
    which = f"ticks {last - ticks + 1} to {last}" if ticks > 1 else f"tick {last}"
    lines = [
        f"[From the autopilot, not the person] Before this message the autopilot ran {which}. "
        "You reviewed each tick in a conversation of its own, which this one doesn't show. Your "
        "notes on them, oldest first:",
        *_note_lines(notes),
    ]
    if ticks > len(notes):
        lines.append(
            f"These are the last {len(notes)} of {ticks}. The others are in the decision log, "
            "which the person can read and you can't."
        )
    return "\n".join([*lines, "[The person's message follows]"])


def _note_lines(notes: Iterable[Note]) -> list[str]:
    return [f"- Tick {note.tick}: {_one_line(note.text)}" for note in notes]


def _one_line(text: str) -> str:
    # Hyphens join the parts of SKU and order names: never cut there.
    return shorten(text, NOTE_LIMIT, placeholder=" ...", break_on_hyphens=False) or "(no note)"


def closed_loop_tick(
    agent: FactoryAgent, loop: ClosedLoop, step: int, total: int
) -> Iterator[AgentEvent]:
    """Tick `step` of `total` in closed-loop control, yielding the events of Claude's turn.

    The planner plans the tick (unless the agent has no planner: then the
    caller did), Claude reviews it in a new conversation that starts with
    `review_prompt(step, total, loop.notes)`, and the plant ticks. If the turn
    failed or was refused, it is recorded as far as it got, the plant works
    the schedule as it stands, and a last event, of kind "fallback", says so.
    In shadow mode the plant's `tick` does nothing: the caller ticks the real one.

    The plant ticks after the turn's last event, so iterate to the end. An
    exception of the planner or the plant is raised.
    """
    agent.plan_tick("closed-loop")
    session_id, failure = str(uuid.uuid4()), None
    shadow = not agent.tools.plant.applies_actions
    prompt = review_prompt(step, total, loop.notes, shadow=shadow)
    for event in agent.stream_message(prompt, loop.user_id, session_id, autopilot_message_id()):
        if event.kind in ("error", "refusal"):
            failure = event
        yield event
    if failure is None:
        _count_review(agent, loop, session_id)
        agent.tools.plant.tick()
    else:
        fallback = _count_failure(agent, loop, session_id, failure)
        agent.tools.plant.tick()
        yield fallback


def _count_review(agent: FactoryAgent, loop: ClosedLoop, session_id: str) -> None:
    """Count a turn Claude completed, and keep its reply as the tick's note."""
    turn = _take_turn(agent, loop, session_id)
    loop.reviewed_ticks += 1
    loop.failed_in_a_row = 0
    _keep_note(agent, loop, turn.events[-1].text)


def _count_failure(
    agent: FactoryAgent, loop: ClosedLoop, session_id: str, failure: AgentEvent
) -> AgentEvent:
    """Count and record a turn that ended in `failure`; returns the "fallback" event that says
    what the plant works its tick with."""
    changes = sum(action["applied"] for action in agent.tools.turn.actions)
    made = f", with the {plural(changes, 'change')} made before the failure" if changes else ""
    stood = f"The planner's schedule stood{made}."
    agent.record_unfinished_turn(
        f"{FAILED_TURN_NOTE}{failure.text}\n{stood}", loop.user_id, session_id
    )
    fallback = AgentEvent("fallback", text=stood)
    turn = _take_turn(agent, loop, session_id)
    # The session keeps a refusal, but not an error.
    turn.events += [fallback] if failure.kind == "refusal" else [failure, fallback]
    loop.failed_turns += 1
    loop.failed_in_a_row += 1
    _keep_note(agent, loop, f"(Your turn failed. {stood})")
    return fallback


def _keep_note(agent: FactoryAgent, loop: ClosedLoop, text: str) -> None:
    """Keep the note of the tick just reviewed, for the next ticks and for `handover`."""
    loop.notes.append(Note(agent.tools.turn.snapshot.tick, text))
    loop.untold_ticks += 1


def _take_turn(agent: FactoryAgent, loop: ClosedLoop, session_id: str) -> Turn:
    """The session's only turn, kept as `loop.last_turn`. Its conversation is dropped: no later
    tick reads it, and a few hundred of them would take up a lot of memory."""
    (turn,) = agent.turns(loop.user_id, session_id)
    agent.end_session(loop.user_id, session_id)
    loop.last_turn = turn
    return turn


def closed_loop_stop_reason(agent: FactoryAgent, loop: ClosedLoop) -> str | None:
    """Why closed-loop control should stop after a tick, or None: Claude's turn failed
    FAILURE_LIMIT ticks in a row, or the plant can't go on (`Plant.stalled_reason`)."""
    if loop.failed_in_a_row >= FAILURE_LIMIT:
        return FAILURE_STOP_REASON
    return agent.tools.plant.stalled_reason()
