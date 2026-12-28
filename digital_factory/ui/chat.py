"""Chat UI for Digital Factory.

Run with:

    streamlit run app.py

Each browser session gets its own emulated plant and conversation. Every tick a
planner in code schedules the plant's orders and Claude reviews the schedule. In
supervised mode a person's messages start the turns: the chat streams Claude's
replies and shows every tool call it makes. On autopilot the loop is closed: Claude
reviews one tick after another on its own, until the ticks run out or it's stopped.
A tick whose turn fails keeps the planner's schedule, and the chat says so. The
sidebar shows the plant: its totals, its machines, the orders that need attention
and one machine's queue.

A turn runs in a worker thread (`TurnRun`). While it does, only that thread reads
or changes the plant: the page draws from the `View` the worker took, so a redraw
in the middle of a turn never meets a plant that is changing.
"""

import base64
import json
import re
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from typing import Any

import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from digital_factory.agent.answers import State
from digital_factory.agent.autopilot import (
    ClosedLoop,
    closed_loop_stop_reason,
    closed_loop_tick,
    handover,
    review_prompt,
    start_run,
)
from digital_factory.agent.control import FactoryAgent
from digital_factory.agent.conversation import AgentEvent
from digital_factory.evaluation.metrics import Metrics, compute
from digital_factory.plant.config import CHANGE_KINDS, ConfigError, load, plural
from digital_factory.plant.interface import JobView, MachineView, OrderView
from digital_factory.plant.orders import OrderError
from digital_factory.plant.summary import is_at_risk, is_late
from digital_factory.ui.session import (
    DB_PATH,
    SessionHistory,
    config_path,
    new_agent,
    no_tick_reason,
)

# Each autopilot tick is a billed Claude turn, so a run is capped.
DEFAULT_AUTOPILOT_TICKS = 10
MAX_AUTOPILOT_TICKS = 50

# Where the sidebar's tables are cut, and how many turns the chat draws: the page
# stays quick on a large plant and after a long run.
TABLE_ROWS = 20
CHAT_TURNS = 30

SIDEBAR_WIDTH = 460  # pixels: room for the tables

COMPACTION_NOTE = (
    "The conversation had grown long, so Claude summarized the earlier messages "
    "and works from that summary now. They are still shown here."
)

SUGGESTIONS = [
    "What needs attention?",
    "Which orders may ship late?",
    "Review the schedule",
]

# What a tool call is called in the chat; {names} are the call's arguments.
TOOL_LABELS = {
    "get_overview": "Read the overview",
    "get_machine": "Look at machine {machine}",
    "get_family": "Look at family {family}",
    "move_job": "Move job {job} to {machine}, position {position}",
    "hold_job": "Hold job {job}",
    "release_job": "Release job {job}",
    "repair_machine": "Repair {machine}",
    "set_stock_cover": "Set the stock cover of {family} to {ticks} ticks",
    "log_issue": "Log an issue: {category}",
}

# Status colors carry state; each is paired with an icon and a label.
WARNING = "#fbb315"
CRITICAL = "#dc3c3d"

ICONS = {
    "ok": '<circle cx="12" cy="12" r="10"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    "warning": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3'
    'L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
    '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "critical": '<polygon points="7.9 2 16.1 2 22 7.9 22 16.1 16.1 22 7.9 22 2 16.1 2 7.9"/>'
    '<path d="M12 8v4"/><path d="M12 16h.01"/>',
}


# --- Formatting ----------------------------------------------------------------


def md(text: str) -> str:
    """Plain text that a person or Claude wrote, for Streamlit's Markdown: line breaks stay, and
    `$`, `~` and `<` are escaped, which it would read as math, strikethrough and HTML. Code in
    backticks is left as it is: nothing is read as Markdown there."""
    escaped = re.sub(
        r"(`+).+?\1|[$~<]",
        lambda found: found[0] if found[1] else f"\\{found[0]}",
        text,
        flags=re.DOTALL,
    )
    return escaped.replace("\n", "  \n")


def md_literal(text: object) -> str:
    """Escape every Markdown character, for text that isn't meant as Markdown: tool arguments
    the model chose, the plant's answers, errors."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$])", r"\\\1", str(text))


def money(value: float) -> str:
    """Compact currency for tiles: $950, $12.9K, $4.2M."""
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1_000_000:
        return f"{sign}${value / 1_000_000:.1f}M"
    if value >= 10_000:
        return f"{sign}${value / 1_000:.1f}K"
    return f"{sign}${value:,.0f}"


def signed_money(value: float) -> str:
    return f"+{money(value)}" if value > 0 else money(value)


def percent(value: float | None) -> str:
    return "–" if value is None else f"{value:.0f}%"


def describe_tool(name: str, args: Mapping[str, Any]) -> str:
    """A short, readable label for a tool call."""
    if name == "find_orders":
        filters = [str(value).replace("_", " ") for value in args.values() if value]
        return f"Look up orders: {md_literal(', '.join(filters) or 'open')}"
    if name not in TOOL_LABELS:
        return md_literal(name)
    said = defaultdict(lambda: "?", {key: md_literal(value) for key, value in args.items()})
    return TOOL_LABELS[name].format_map(said)


def answered_label(label: str, result: AgentEvent) -> str:
    """A tool call's label once it is answered: for a change, what the plant said of it, whether
    it made the change or refused it."""
    if result.is_error:
        return f"{label} · failed"
    if result.tool_name in CHANGE_KINDS:
        return md_literal(result.text.partition("\n")[0])
    return label


# --- Session --------------------------------------------------------------------


@dataclass(frozen=True)
class View:
    """What the sidebar shows of the plant, read at one moment."""

    state: State
    metrics: Metrics  # of the session's ticks so far


def read_view(agent: FactoryAgent, history: SessionHistory) -> View:
    plant, settings = agent.tools.plant, agent.tools.settings
    state = State(plant.snapshot(), plant.forecast(), settings, plant.config)
    return View(state, compute(history.own_path))


@dataclass
class AutopilotRun:
    """The autopilot while it is on: the tick it is at, of how many."""

    total: int
    step: int = 0
    stop: bool = False  # stop once the tick in progress is over


def start_new_session() -> None:
    """A fresh plant, agent and conversation for this browser session.

    The plant gets a new random seed, so each session faces its own orders.
    """
    ss = st.session_state
    config = load(config_path())
    history = SessionHistory(DB_PATH)
    agent = new_agent(config, history=history)
    ss.history = history
    ss.view = read_view(agent, history)
    ss.loop = ClosedLoop()  # the autopilot's, for all the session's runs
    ss.session_id = str(uuid.uuid4())  # of the person's conversation
    ss.turns = []  # the turns that are over, a person's and the autopilot's, in order
    ss.pending = None  # a person's message waiting to be sent
    ss.not_sent = None  # why the last one wasn't sent, if it wasn't
    ss.run = None  # the TurnRun in progress
    ss.autopilot = None  # the AutopilotRun, while it is on
    ss.autopilot_result = None  # how the last autopilot run ended
    ss.agent = agent


def end_session() -> None:
    """Called by the New session button: the next script run starts one."""
    del st.session_state.agent


def busy() -> bool:
    """Whether a turn is queued or running, or the autopilot is on.

    The inputs are disabled while busy, so a second message can't interrupt
    a turn or interleave with the autopilot's.
    """
    ss = st.session_state
    return bool(ss.pending) or ss.run is not None or ss.autopilot is not None


def queue_prompt(text: str | None = None) -> None:
    """Called when a message is sent; the turn runs on the next script run, if the plant has a
    tick left for it."""
    ss = st.session_state
    ss.not_sent = no_tick_reason(ss.agent.tools.plant)
    if ss.not_sent is None:
        ss.pending = text if text is not None else ss.chat_text


def start_autopilot() -> None:
    ss = st.session_state
    total = int(ss.autopilot_ticks)
    try:
        ss.agent.tools.plant.check_run(total)  # an order history ends at its last tick
    except ValueError as error:
        ss.autopilot_result = f"Not started: {error}"
        return
    start_run(ss.loop)
    ss.autopilot = AutopilotRun(total)
    ss.autopilot_result = None


def end_autopilot(result: str) -> None:
    st.session_state.autopilot = None
    st.session_state.autopilot_result = result


def stop_autopilot() -> None:
    autopilot = st.session_state.autopilot
    if autopilot is None:
        return
    if st.session_state.run is None:
        # Between ticks, nothing is running: stop now.
        end_autopilot(f"Stopped by you after {autopilot.step} of {autopilot.total} ticks.")
    else:
        autopilot.stop = True  # the tick in progress finishes first


# --- Turns ----------------------------------------------------------------------


@dataclass
class ChatTurn:
    """A turn as the chat shows it: the message that started it, the planner's part of its tick,
    and its events. The page keeps them itself, because the agent's conversation has neither the
    autopilot's turns nor a failed turn's error."""

    prompt: str
    autopilot: bool = False
    planned: str = ""  # the tick, and what the planner did; empty when planning failed
    events: list[AgentEvent] = field(default_factory=list)
    refused: frozenset[str] = frozenset()  # the answers to the changes that were refused

    def unsuccessful(self, result: AgentEvent) -> bool:
        """Whether a tool call failed, or asked for a change that was refused."""
        return result.is_error or result.text in self.refused


@dataclass
class TurnRun:
    """One turn, running in a worker thread so that it always finishes.

    Streamlit stops a script run partway whenever the page reruns, for
    example when Stop is clicked. A turn cut off between a tool call and its
    result would leave the session with an unanswered tool call, and every
    later request in it would fail. So the turn runs in its own thread and
    records its events; each script run draws them as far as they have got
    and waits for the rest.
    """

    turn: ChatTurn
    view: View  # the plant before the tick is planned, then as planned, then after the tick
    planned: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    stop_reason: str | None = None  # why the autopilot must stop after this tick, if it must
    failure: str | None = None  # what failed, when it was the planner or the plant


def person_turn(
    agent: FactoryAgent, loop: ClosedLoop, prompt: str, session_id: str
) -> Iterator[AgentEvent]:
    """The turn a person's message starts. What the autopilot did since the last one is handed
    over only here, when the message is really sent: it is told once."""
    yield from agent.stream_message(prompt, loop.user_id, session_id, preface=handover(loop))


def work_turn(
    run: TurnRun,
    events: Iterator[AgentEvent],
    agent: FactoryAgent,
    loop: ClosedLoop,
    history: SessionHistory,
) -> None:
    """Run a turn to its end, in the worker thread: no Streamlit calls in here.

    The tick is planned first, so that the page can show the schedule Claude
    reviews; the turn finds it planned. A failure of Claude's turn is one of
    its events. An exception is the planner's or the plant's: the page shows
    it and goes on.
    """
    try:
        agent.plan_tick("closed-loop" if run.turn.autopilot else "supervised")
        activity = agent.tools.turn
        if activity.plan is not None:
            run.turn.planned = f"Tick {activity.snapshot.tick}. Planner: {activity.plan.note}"
        run.view = read_view(agent, history)
        run.planned.set()
        for event in events:
            if event.kind == "tool_result":
                changes = agent.tools.turn.actions
                run.turn.refused = frozenset(c["message"] for c in changes if not c["ok"])
            run.turn.events.append(event)
        run.view = read_view(agent, history)
        run.stop_reason = closed_loop_stop_reason(agent, loop)
    except Exception as error:
        # Any kind of failure: the page says what failed, and the server's log gets the rest.
        run.failure = f"the planner or the plant failed ({type(error).__name__}: {error})"
        raise
    finally:
        run.planned.set()
        run.done.set()


def start_turn(turn: ChatTurn, events: Iterator[AgentEvent]) -> TurnRun:
    """Start a turn in a worker thread, its steps being `events`, and wait until its tick is
    planned. `events` is a generator that only runs once the worker iterates it."""
    ss = st.session_state
    run = TurnRun(turn, ss.view)
    threading.Thread(
        target=work_turn,
        args=(run, events, ss.agent, ss.loop, ss.history),
        name="factory-turn",
        daemon=True,
    ).start()
    ss.run = run
    run.planned.wait()
    return run


def start_next_turn() -> TurnRun | None:
    """Start the turn that is due, if any: a person's message, or the next autopilot tick."""
    ss = st.session_state
    if ss.pending:
        prompt, ss.pending = ss.pending, None
        return start_turn(ChatTurn(prompt), person_turn(ss.agent, ss.loop, prompt, ss.session_id))
    autopilot = ss.autopilot
    if autopilot is None:
        return None
    if autopilot.stop or autopilot.step >= autopilot.total:
        # No tick is due (finish_turn normally ends the run first): don't stay busy.
        end_autopilot(f"Stopped after {autopilot.step} of {autopilot.total} ticks.")
        return None
    autopilot.step += 1
    step, total = autopilot.step, autopilot.total
    # Shown without the notes Claude is sent with it: they are the replies above it in the chat.
    turn = ChatTurn(review_prompt(step, total), autopilot=True)
    return start_turn(turn, closed_loop_tick(ss.agent, ss.loop, step, total))


def joined(events: Sequence[AgentEvent]) -> list[AgentEvent]:
    """A finished turn's events with the pieces of each reply joined, and without the partial
    text of a refused one."""
    whole: list[AgentEvent] = []
    for event in events:
        last = whole[-1] if whole and whole[-1].kind == "text" else None
        if last is not None and event.kind == "text":
            whole[-1] = AgentEvent("text", text=last.text + event.text)
            continue
        if last is not None and event.kind == "refusal":
            whole.pop()
        whole.append(event)
    return whole


def finish_turn(run: TurnRun) -> None:
    """Keep a finished turn and the plant it left, and stop the autopilot if it's time."""
    ss = st.session_state
    turn = run.turn
    turn.events = joined(turn.events)
    if run.failure:
        turn.events.append(AgentEvent("error", text=run.failure))
    ss.turns.append(turn)
    ss.view = run.view
    ss.run = None

    autopilot = ss.autopilot
    if autopilot is None or not turn.autopilot:
        return
    after = f"after {autopilot.step} of {autopilot.total} ticks"
    if run.failure:
        end_autopilot(f"Stopped in tick {autopilot.step} of {autopilot.total}: {run.failure}.")
    elif run.stop_reason:
        end_autopilot(f"Stopped {after}: {run.stop_reason}.")
    elif autopilot.stop:
        end_autopilot(f"Stopped by you {after}.")
    elif autopilot.step >= autopilot.total:
        end_autopilot(f"Finished {plural(autopilot.total, 'tick')}.")


# --- Chat -----------------------------------------------------------------------


def show_error(text: str) -> None:
    st.error(f"The turn failed: {md_literal(text)}", icon=":material/error:")


def show_tool_input(step: DeltaGenerator, args: Mapping[str, Any]) -> None:
    if args:
        step.caption("Input")
        step.code(json.dumps(args), language="json", wrap_lines=True)


def show_tool_result(step: DeltaGenerator, result: AgentEvent) -> None:
    step.caption("Error" if result.is_error else "Result")
    step.code(result.text, language=None, wrap_lines=True)


def render_tool_step(turn: ChatTurn, call: AgentEvent, result: AgentEvent | None) -> None:
    """A finished tool call: its input and, if it has one, its result.

    It looks like the live view's `st.status`, which would do here too, but
    waits 50 ms for each step drawn: seconds, after a run of the autopilot.
    """
    label = describe_tool(call.tool_name, call.tool_args)
    failed = result is not None and turn.unsuccessful(result)
    step = st.expander(
        answered_label(label, result) if result else label,
        icon=":material/error:" if failed else ":material/check:",
    )
    show_tool_input(step, call.tool_args)
    if result is not None:
        show_tool_result(step, result)


def render_reply(turn: ChatTurn) -> None:
    """Claude's side of a finished turn: its text and a step for each tool call."""
    results = {event.tool_call_id: event for event in turn.events if event.kind == "tool_result"}
    for event in turn.events:
        if event.kind == "compaction":
            st.caption(COMPACTION_NOTE)
        elif event.kind == "refusal":
            st.warning(event.text, icon=":material/block:")
        elif event.kind == "error":
            show_error(event.text)
        elif event.kind == "text" and event.text:
            st.markdown(md(event.text))
        elif event.kind == "tool_call":
            render_tool_step(turn, event, results.get(event.tool_call_id))


def render_prompt(turn: ChatTurn) -> None:
    """The message that started a turn: a person's, or the autopilot's."""
    if turn.autopilot:
        with st.chat_message("autopilot", avatar=":material/autorenew:"):
            st.caption(turn.prompt)
    else:
        with st.chat_message("user"):
            st.markdown(md(turn.prompt))


def render_fallback(events: Sequence[AgentEvent]) -> None:
    """What the plant worked an autopilot tick with when Claude's turn failed: a step of its
    own, after the turn."""
    for event in events:
        if event.kind == "fallback":
            with st.chat_message("fallback", avatar=":material/rule:"):
                st.caption(event.text)


def render_history(turns: Sequence[ChatTurn]) -> None:
    earlier = len(turns) - CHAT_TURNS
    if earlier > 0:
        st.caption(
            f"{plural(earlier, 'earlier turn')} not shown. The decision log in {DB_PATH} has "
            "Claude's note on every tick."
        )
    for turn in turns[-CHAT_TURNS:]:
        render_prompt(turn)
        with st.chat_message("assistant"):
            st.caption(turn.planned)
            # Stands in for the live view's "Thinking…" slot. With the same
            # layout, redrawing a turn replaces its live elements one for
            # one; otherwise Streamlit keeps the leftover one on screen,
            # faded, until the script run ends, which on autopilot is a
            # whole tick later.
            st.empty()
            render_reply(turn)
        render_fallback(turn.events)


class LiveTurnView:
    """Draws a turn's events in Claude's chat bubble as they arrive."""

    def __init__(self, turn: ChatTurn) -> None:
        self.turn = turn
        self.text_slot, self.text = None, ""
        self.steps = {}

    def draw(self, event: AgentEvent) -> None:
        if event.kind == "text":
            self.draw_text(event.text)
        elif event.kind == "tool_call":
            self.draw_tool_call(event)
        elif event.kind == "tool_result" and event.tool_call_id in self.steps:
            self.draw_tool_result(event)
        elif event.kind == "compaction":
            self.text_slot = None  # later text goes below the note
            st.caption(COMPACTION_NOTE)
        elif event.kind == "refusal":
            if self.text_slot is not None:
                self.text_slot.empty()  # a refused reply's partial text is discarded
            st.warning(event.text, icon=":material/block:")
        elif event.kind == "error":
            show_error(event.text)

    def draw_text(self, text: str) -> None:
        if self.text_slot is None:
            self.text_slot, self.text = st.empty(), ""
        self.text += text
        self.text_slot.markdown(md(self.text))

    def draw_tool_call(self, event: AgentEvent) -> None:
        self.text_slot = None  # later text goes below this step
        label = describe_tool(event.tool_name, event.tool_args)
        step = st.status(label, state="running")
        self.steps[event.tool_call_id] = (step, label)
        show_tool_input(step, event.tool_args)

    def draw_tool_result(self, event: AgentEvent) -> None:
        step, label = self.steps[event.tool_call_id]
        show_tool_result(step, event)
        state = "error" if self.turn.unsuccessful(event) else "complete"
        step.update(label=answered_label(label, event), state=state)


def render_live_turn(run: TurnRun) -> None:
    """Draw a running turn as its events arrive, until it is over."""
    render_prompt(run.turn)
    with st.chat_message("assistant"):
        st.caption(run.turn.planned)
        view = LiveTurnView(run.turn)
        thinking = st.empty()
        thinking.caption("Thinking…")
        seen = 0
        while True:
            finished = run.done.is_set()  # checked first, so no event after it is missed
            events = run.turn.events[seen:]
            seen += len(events)
            for event in events:
                thinking.empty()
                view.draw(event)
            if finished:
                break
            if not events:
                time.sleep(0.05)
        thinking.empty()
    render_fallback(run.turn.events)


def render_welcome() -> None:
    st.markdown(
        "Ask about the plant, or tell Claude what to change. Every message moves the clock on "
        "one tick, about an hour: the planner schedules the orders that came in, Claude reviews "
        "the schedule and answers you, and the machines work. Or start the autopilot in the "
        "sidebar, and Claude reviews one tick after another on its own."
    )
    columns = st.columns(len(SUGGESTIONS))
    for column, suggestion in zip(columns, SUGGESTIONS, strict=True):
        column.button(
            suggestion,
            on_click=queue_prompt,
            args=(suggestion,),
            width="stretch",
            disabled=busy(),
        )


# --- Sidebar --------------------------------------------------------------------


def accent() -> str:
    """The page's accent color in its current light or dark theme."""
    return "#338ced" if st.context.theme.type == "dark" else "#257de0"


def bar(filled: float, color: str) -> str:
    """A bar filled to a percentage, as HTML."""
    return (
        f'<div style="height:6px;border-radius:3px;background:{color}38;overflow:hidden">'
        f'<div style="width:{filled:.0f}%;height:100%;background:{color}"></div></div>'
    )


def render_autopilot_controls() -> None:
    ss = st.session_state
    autopilot = ss.autopilot
    st.header("Autopilot")
    st.number_input(
        "Ticks to run",
        min_value=1,
        max_value=MAX_AUTOPILOT_TICKS,
        value=DEFAULT_AUTOPILOT_TICKS,
        key="autopilot_ticks",
        disabled=busy(),
        help="Each tick is one Claude turn, billed like a message.",
    )
    if autopilot is None:
        st.button(
            "Start autopilot",
            icon=":material/play_arrow:",
            on_click=start_autopilot,
            disabled=busy(),
            width="stretch",
        )
        st.caption(
            md_literal(ss.autopilot_result)
            if ss.autopilot_result
            else "Claude reviews the schedule on its own, one turn per tick, until the ticks run "
            "out or you stop it. If a turn fails, the planner's schedule stands for that tick."
        )
        return

    step, total = autopilot.step, autopilot.total
    st.html(
        f'<div style="font-size:0.875rem;margin-bottom:8px">Running tick {step} of {total}</div>'
        + bar(100 * (step - 1) / total, accent())
    )
    st.button(
        "Stop",
        icon=":material/stop:",
        on_click=stop_autopilot,
        disabled=autopilot.stop,
        width="stretch",
        help="Stops once the current tick is over, so no turn is left half done.",
    )
    if autopilot.stop:
        st.caption("Stopping once this tick is over.")


def render_tiles(view: View) -> None:
    """The plant's totals now, and how it has done this session."""
    snapshot, metrics = view.state.snapshot, view.metrics
    tick, cash = st.columns(2)
    tick.metric(
        "Tick",
        snapshot.tick,
        help="One tick is about an hour. The clock moves on one tick per turn.",
    )
    made = snapshot.cash - view.state.config.starting_cash
    cash.metric(
        "Cash",
        money(snapshot.cash),
        delta=signed_money(made) if round(made) else None,
        help=f"\\${snapshot.cash:,.2f}. The change is since the session started.",
    )
    is_open, late, at_risk = st.columns(3)
    is_open.metric(
        "Open orders", len(snapshot.orders), help="Made-to-order orders that haven't shipped."
    )
    late.metric(
        "Late",
        sum(is_late(order, snapshot.tick) for order in snapshot.orders),
        help="Open orders whose due tick has passed.",
    )
    at_risk.metric(
        "At risk",
        sum(is_at_risk(order, snapshot.tick) for order in snapshot.orders),
        help="Open orders that aren't late yet, but are expected to finish after their due tick.",
    )
    on_time, fill_rate = st.columns(2)
    on_time.metric(
        "On-time delivery",
        percent(metrics.on_time_delivery_pct),
        help="This session so far: of the made-to-order orders that have come due, the share "
        "that shipped by their due tick.",
    )
    fill_rate.metric(
        "Fill rate",
        percent(metrics.fill_rate_pct),
        help="This session so far: of the units ordered of made-to-stock products, the share "
        "that was in stock.",
    )


def machine_condition(machine: MachineView, below: float) -> tuple[str, str, str]:
    """A machine's condition: its color, its icon and what it means. `below` is the health under
    which it may break down."""
    if machine.broken:
        return CRITICAL, "critical", "Broken down: it makes nothing until it is repaired"
    if machine.health < below:
        return WARNING, "warning", f"Worn: below {below:g}% it may break down"
    return accent(), "ok", "Running normally"


def machine_row(machine: MachineView, below: float, jobs: int, ticks: int) -> str:
    """A machine's row of the machines table, as HTML."""
    color, icon, meaning = machine_condition(machine, below)
    # st.html strips inline <svg>, so the icon goes in as an image.
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="2.5" stroke-linecap="round" '
        f'stroke-linejoin="round">{ICONS[icon]}</svg>'
    )
    source = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    health = "Broken" if machine.broken else f"{machine.health:.0f}%"
    queue = f"{plural(jobs, 'job')}, {plural(ticks, 'tick')}" if jobs else "–"
    return f"""
      <tr title="{meaning}">
        <td style="padding:3px 8px 3px 0;white-space:nowrap">
          <img src="{source}" width="14" height="14" alt="{meaning}"
               style="display:inline;vertical-align:-2px;margin-right:6px">{escape(machine.name)}
        </td>
        <td style="padding:3px 8px 3px 0;opacity:0.7">{escape(machine.group)}</td>
        <td style="padding:3px 8px 3px 0;width:40%">{bar(machine.health, color)}</td>
        <td style="padding:3px 16px 3px 0;text-align:right">{health}</td>
        <td style="padding:3px 0;text-align:right;white-space:nowrap">{queue}</td>
      </tr>"""


def render_machines(state: State) -> None:
    """Each machine's health and queue, a line each."""
    machines = state.snapshot.machines
    below = {machine.name: machine.breakdown.below_health for machine in state.config.machines}
    rows = "".join(
        machine_row(m, below[m.name], len(state.queues[m.name]), state.work[m.name])
        for m in machines[:TABLE_ROWS]
    )
    st.subheader("Machines", help="Each machine's health, its queue, and the ticks that takes.")
    st.html(
        '<table style="width:100%;border-collapse:collapse;font-size:0.875rem;'
        f'font-variant-numeric:tabular-nums"><tbody>{rows}</tbody></table>'
    )
    more_rows(len(machines), "machine")


def more_rows(found: int, noun: str) -> None:
    """Under a table that was cut, how many more there are. Under one that wasn't, an empty slot:
    it clears the line of an earlier script run, which would stay on screen, faded, until the
    turn in progress is over."""
    if found > TABLE_ROWS:
        st.caption(f"And {plural(found - TABLE_ROWS, f'more {noun}')}.")
    else:
        st.empty()


def attention(state: State) -> list[OrderView]:
    """The open orders that need attention, those whose lateness costs the most first."""
    tick = state.snapshot.tick
    return [
        order
        for order in state.urgent_first
        if order.rush or is_late(order, tick) or is_at_risk(order, tick)
    ]


def order_row(state: State, order: OrderView) -> dict[str, Any]:
    tick = state.snapshot.tick
    words = (
        ("late", is_late(order, tick)),
        ("at risk", is_at_risk(order, tick)),
        ("rush", order.rush),
    )
    return {
        "Order": order.id,
        "SKU": order.sku,
        "Status": ", ".join(word for word, yes in words if yes).capitalize(),
        "Due": order.due_at,
        "Finish": order.expected_finish,
        "Loses": round(state.loses(order)),
    }


def render_orders(state: State) -> None:
    st.subheader(
        "Orders that need attention",
        help="Late, at risk and rush orders, the most costly first. Loses is the money their "
        "lateness still costs if nothing changes.",
    )
    orders = attention(state)
    if orders:
        render_table(
            [order_row(state, order) for order in orders[:TABLE_ROWS]],
            {
                "Status": st.column_config.Column(width=100),
                "Loses": st.column_config.NumberColumn(format="$%,d", width=65),
            },
        )
    else:
        st.caption("No open order is late, at risk or a rush order.")
    more_rows(len(orders), "order")


def render_table(rows: list[dict[str, Any]], columns: Mapping[str, Any]) -> None:
    """A table of the sidebar. `columns` configures the columns that need it; Due and Finish are
    narrow, to leave room for the names, and an empty cell shows a dash."""
    narrow = {name: st.column_config.Column(width=50) for name in ("Due", "Finish")}
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config=narrow | dict(columns),
        placeholder="–",
    )


def job_row(state: State, job: JobView, broken: bool) -> dict[str, Any]:
    position = state.positions[job.id]
    if position is None:
        place = "Paused" if broken else "Running"
    else:
        place = f"{position}, held" if job.state == "held" else str(position)
    return {
        "Place": place,
        "Job": job.id,
        "SKU": job.sku,
        "Units": job.qty,
        "Due": "stock" if job.due_at is None else str(job.due_at),
        "Finish": job.expected_finish,
    }


def render_queue(state: State) -> None:
    """The queue of the machine chosen in a select box."""
    names = [machine.name for machine in state.snapshot.machines]
    st.subheader(
        "A machine's queue",
        help="Its jobs in order. Place 0 starts next, after the running job. A job for stock "
        "has no due tick.",
    )
    chosen = st.selectbox("Machine", names, key="queue_machine", label_visibility="collapsed")
    jobs = state.queues[chosen]
    if jobs:
        broken = state.machine(chosen).broken
        render_table(
            [job_row(state, job, broken) for job in jobs[:TABLE_ROWS]],
            {"Due": st.column_config.Column(alignment="right", width=50)},
        )
    else:
        st.caption(f"{chosen} has no job.")
    more_rows(len(jobs), "job")


def render_sidebar(view: View) -> None:
    agent = st.session_state.agent
    plant = agent.tools.plant
    with st.sidebar:
        # A container each: a line more or less in one section doesn't move the next ones, whose
        # leftovers would stay on screen until the turn in progress is over.
        with st.container():
            render_autopilot_controls()
        with st.container():
            st.header("Plant")
            render_tiles(view)
        with st.container():
            render_machines(view.state)
        with st.container():
            render_orders(view.state)
        with st.container():
            render_queue(view.state)

        st.divider()
        st.caption(
            f"Plant {md_literal(plant.config.name)}, seed {plant.seed}. "
            f"Planner {md_literal(agent.planner.name)}. Model {md_literal(agent.model_name)}.",
            help="The seed fixes the plant's orders. A new session picks a new one.",
        )
        st.button(
            "New session",
            icon=":material/restart_alt:",
            on_click=end_session,
            disabled=busy(),
            help="Start over with a new plant and an empty conversation.",
        )


# --- Page -----------------------------------------------------------------------


def ready() -> bool:
    """Start the browser session's plant if it has none; False, with a message, if its config
    can't be used."""
    if "agent" in st.session_state:
        return True
    try:
        start_new_session()
    except (ConfigError, OrderError) as error:
        st.error(f"The plant can't start: {md_literal(error)}", icon=":material/error:")
        return False
    return True


def main() -> None:
    """Draw the page. Streamlit runs the launcher, and so this, on every interaction."""
    st.set_page_config(
        page_title="Digital Factory",
        page_icon=":material/factory:",
        initial_sidebar_state=SIDEBAR_WIDTH,
    )
    st.title("Digital Factory")
    st.caption("Claude reviews a planner's schedule of an emulated plant, tick by tick.")
    if not ready():
        return
    ss = st.session_state

    # A turn left running by an earlier script run carries on; otherwise the turn
    # that is due starts now, before the sidebar is drawn so that it shows it.
    run = ss.run or start_next_turn()

    st.chat_input("Message Claude", key="chat_text", on_submit=queue_prompt, disabled=busy())
    render_sidebar(run.view if run else ss.view)

    if ss.turns:
        render_history(ss.turns)
    elif run is None:
        render_welcome()
    if ss.not_sent:
        st.warning(
            f"Not sent: each message is a tick of the plant. {md_literal(ss.not_sent)}",
            icon=":material/block:",
        )

    if run is not None:
        render_live_turn(run)
        finish_turn(run)
        st.rerun()  # redraw the sidebar, and start the next autopilot tick if one is due
