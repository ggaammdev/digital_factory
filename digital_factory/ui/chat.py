"""Chat page for Digital Factory.

Run with:

    streamlit run app.py

A planner runs an emulated plant, a tick at a time or on autopilot, and a person
watches it, steps it and talks to Claude, who answers questions and carries out
what they ask for. Each browser session has its own plant and conversation. The
sidebar (`ui/sidebar.py`) shows the plant, and this module the chat: messages with
Claude's replies and tool calls, and what the ticks brought.

A thread of the session's own runs the plant (`ui/worker.py`). The page only asks
it for things and draws what it publishes. The session's state holds that
worker and a few facts, never the plant itself.

The redraw: the sidebar and the chat are a fragment each, which Streamlit runs
again by itself every `_interval` while something goes on. The chat box stands
outside them, so a redraw leaves alone what is being typed. How often they run, and
whether the chat box takes a message, is set by a run of the whole page, so a
fragment that finds this out of date (`_current`) has the whole page run again.
"""

import json
import time
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

import streamlit as st

from digital_factory.agent.conversation import AgentEvent
from digital_factory.agent.operator_tools import CHANGING_TOOLS
from digital_factory.plant.config import load, plural
from digital_factory.policies.policy_files import has_policy
from digital_factory.ui import sidebar
from digital_factory.ui.formatting import md, md_literal, money
from digital_factory.ui.session import (
    DB_PATH,
    SessionHistory,
    config_path,
    new_operator,
    training_command,
)
from digital_factory.ui.worker import PACE, Entry, Line, Message, Published, Ticks, Worker

# Seconds between two redraws: while the plant runs, and while Claude writes.
RUNNING, ANSWERING = 0.5, 0.3
# Seconds a run of the whole page waits at its end, for Streamlit to send what it drew. A redraw
# that is due by then starts at once and drops what wasn't sent: the sidebar would be empty for a
# moment and jump to its top.
SENDING = 0.1

CHAT_ENTRIES = 30  # how many the chat draws, so that the page stays quick after a long session
NOTE_CHARACTERS = 160  # where the planner's note on the next tick is cut

SIDEBAR_WIDTH = 460  # pixels: room for the tables

COMPACTION_NOTE = (
    "The conversation had grown long, so Claude summarized the earlier messages "
    "and works from that summary now. They are still shown here."
)

SUGGESTIONS = [
    "What needs attention?",
    "Which orders may ship late?",
    "Run 20 ticks",
]

# What a tool call is called in the chat; {names} are the call's arguments.
TOOL_LABELS = {
    "get_overview": "Read the overview",
    "get_machine": "Look at machine {machine}",
    "get_family": "Look at family {family}",
    "get_recent_ticks": "Look back {ticks} ticks",
    "explain_job": "Look up why job {job} is where it is",
    "start_autopilot": "Set the autopilot to run {ticks} ticks",
    "pause_autopilot": "Pause the autopilot",
    "move_job": "Move job {job} to {machine}, position {position}",
    "drop_lock": "Drop the lock of job {job}",
    "hold_job": "Hold job {job}",
    "release_job": "Release job {job}",
    "repair_machine": "Repair {machine}",
    "set_stock_cover": "Set the stock cover of {family} to {ticks} ticks",
    "log_issue": "Log an issue: {category}",
}


# --- Session --------------------------------------------------------------------


def start_session() -> None:
    """A fresh plant, planner, operator and conversation for this browser session.

    The plant gets a new random seed, so each session faces its own orders.
    """
    path = config_path()
    config = load(path)
    history = SessionHistory(DB_PATH)
    operator = new_operator(config, history=history)
    st.session_state.about = sidebar.About(
        plant=config.name,
        seed=operator.loop.plant.seed,
        planner=operator.loop.planner.name,
        model=operator.model_name,
        training=None if has_policy(config) else training_command(path),
    )
    st.session_state.worker = Worker(operator, history, PACE)


def end_session() -> None:
    """Called by the New session button: the run of the page that follows starts one."""
    st.session_state.worker.close()
    del st.session_state.worker


def ready() -> bool:
    """Start the browser session's plant if it has none; False, with a message, if its config or
    its planner's policy can't be used."""
    if "worker" in st.session_state:
        return True
    try:
        start_session()
    except ValueError as error:
        st.error(f"The plant can't start: {md_literal(error)}", icon=":material/error:")
        return False
    return True


def send(text: str | None = None) -> None:
    """Called when a message is sent, or a suggestion is clicked."""
    text = st.session_state.chat_text if text is None else text
    if text.strip():  # the API refuses an empty message
        st.session_state.worker.send(text)


# --- Redrawing ------------------------------------------------------------------


def _interval(now: Published) -> float | None:
    """How often the page is to be drawn again; None while nothing goes on."""
    if not now.busy:
        return None
    return ANSWERING if now.answering else RUNNING


def _needs(now: Published) -> tuple[float | None, int]:
    """What a run of the whole page is good for: as long as this stays the same, the fragments
    can draw by themselves. At rest none of them does, so any change needs the whole page."""
    return _interval(now), 0 if now.busy else now.version


def _current() -> Published:
    """What there is to draw now, for a fragment. If that needs a run of the whole page, or the
    session was ended, this doesn't return, and the page runs."""
    worker = st.session_state.get("worker")
    if worker is None or _needs(worker.published) != st.session_state.drawn_for:
        st.rerun()
    return worker.published


def draw_sidebar() -> None:
    sidebar.draw(_current(), st.session_state.about, end_session)


def draw_chat() -> None:
    now = _current()
    if now.entries or now.waiting:
        render_entries(now)
    elif not now.failure:
        render_welcome()
    if now.failure:
        st.error(
            f"{md_literal(now.failure)} Nothing more can be done in this session. Click **New "
            "session** to start over.",
            icon=":material/error:",
        )


# --- Claude's turns -------------------------------------------------------------


def describe_tool(name: str, args: Mapping[str, Any]) -> str:
    """A short, readable label for a tool call."""
    if name == "find_orders":
        filters = [str(value).replace("_", " ") for value in args.values() if value]
        return f"Look up orders: {md_literal(', '.join(filters) or 'open')}"
    if name not in TOOL_LABELS:
        return md_literal(name)
    said = defaultdict(lambda: "?", {key: md_literal(value) for key, value in args.items()})
    return TOOL_LABELS[name].format_map(said)


def answered_label(label: str, message: Message, result: AgentEvent) -> str:
    """A tool call's label once it is answered: for a change, what the plant or the loop said of
    it. Of the ticks that Claude set it says nothing more: their own entry shows them."""
    if result.is_error:
        return f"{label} · failed"
    if message.unsuccessful(result) or (
        result.tool_name in CHANGING_TOOLS and result.tool_name != "start_autopilot"
    ):
        return md_literal(result.text.partition("\n")[0])
    return label


def render_tool_step(message: Message, number: int) -> None:
    """The tool call that is the message's event of this number: its input and, once it has one,
    its result.

    An expander, although `st.status` is made for this: that one waits 50 ms each
    time it is drawn, and the chat is drawn again and again.
    """
    call = message.events[number]
    result = next(
        (
            event
            for event in message.events[number:]
            if event.kind == "tool_result" and event.tool_call_id == call.tool_call_id
        ),
        None,
    )
    label, icon = describe_tool(call.tool_name, call.tool_args), ":material/pending:"
    if result is not None:
        label = answered_label(label, message, result)
        icon = ":material/error:" if message.unsuccessful(result) else ":material/check:"
    with st.expander(label, icon=icon):
        if call.tool_args:
            st.caption("Input")
            st.code(json.dumps(call.tool_args), language="json", wrap_lines=True)
        if result is not None:
            st.caption("Error" if result.is_error else "Result")
            st.code(result.text, language=None, wrap_lines=True)


def render_event(message: Message, number: int) -> None:
    event = message.events[number]
    if event.kind == "text":
        st.markdown(md(event.text))
    elif event.kind == "tool_call":
        render_tool_step(message, number)
    elif event.kind == "compaction":
        st.caption(COMPACTION_NOTE)
    elif event.kind == "refusal":
        st.warning(event.text, icon=":material/block:")
    elif event.kind == "error":
        st.error(f"The turn failed: {md_literal(event.text)}", icon=":material/error:")


def render_message(message: Message) -> None:
    """A person's message, and Claude's turn on it as far as it has got."""
    with st.chat_message("user"):
        st.markdown(md(message.prompt))
    with st.chat_message("assistant"):
        for number in range(len(message.events)):
            render_event(message, number)
        writing = bool(message.events) and message.events[-1].kind == "text"
        if not message.over and not writing:
            st.caption("Thinking…")
        elif not message.events:
            st.caption("Claude gave no reply.")


# --- The other entries ----------------------------------------------------------


def brought(ticks: Ticks) -> str:
    """What some ticks brought together, in a line."""
    late = f" ({ticks.late} late)" if ticks.late else ""
    parts = [f"{plural(ticks.shipped, 'order')} shipped{late}"]
    if ticks.cancelled:
        parts.append(f"{plural(ticks.cancelled, 'order')} cancelled")
    if ticks.units_lost:
        parts.append(f"{plural(ticks.units_lost, 'unit')} lost for want of stock")
    change = f"{'down' if ticks.cash < 0 else 'up'} {money(abs(ticks.cash))}"
    return f"{', '.join(parts)}. Cash {change}."


def span(ticks: Ticks) -> str:
    if ticks.worked == 1:
        return f"tick {ticks.first}"
    return f"ticks {ticks.first} to {ticks.last}"


def doing(now: Published) -> str:
    """What the autopilot's run that is on does now."""
    if now.answering:
        return "Waits while Claude answers."
    note = now.view.note
    if len(note) > NOTE_CHARACTERS:
        note = f"{note[:NOTE_CHARACTERS].rstrip()}..."
    return f"Next, tick {now.view.state.snapshot.tick}. {note}"


def render_run(run: Ticks, now: Published) -> None:
    """A run of the autopilot: how far it is, what it brought, and what it does or how it ended."""
    with st.chat_message("autopilot", avatar=":material/autorenew:"):
        worked = f", {span(run)}" if run.worked else ""
        st.markdown(f"Autopilot: {run.worked} of {plural(run.asked, 'tick')}{worked}")
        lines = [brought(run)] if run.worked else []
        st.caption(md("\n".join([*lines, run.ended or doing(now)])))


def render_steps(steps: Ticks) -> None:
    with st.chat_message("step", avatar=":material/skip_next:"):
        st.caption(md(f"Stepped {span(steps)}: {brought(steps)}"))


def render_line(line: Line) -> None:
    icon = ":material/block:" if line.refused else ":material/touch_app:"
    with st.chat_message("person", avatar=icon):
        st.caption(md(line.text))


def render_entry(entry: Entry, now: Published) -> None:
    if isinstance(entry, Message):
        render_message(entry)
    elif isinstance(entry, Line):
        render_line(entry)
    elif entry.asked is None:
        render_steps(entry)
    else:
        render_run(entry, now)


def render_entries(now: Published) -> None:
    earlier = len(now.entries) - CHAT_ENTRIES
    if earlier > 0:
        st.caption(
            f"{plural(earlier, 'earlier item')} not shown. The decision log "
            f"in {DB_PATH} has every tick, and every message with Claude's reply."
        )
    for entry in now.entries[-CHAT_ENTRIES:]:
        render_entry(entry, now)
    for message in now.waiting:
        with st.chat_message("user"):
            st.markdown(md(message.prompt))
            st.caption("Waiting for Claude")


def render_welcome() -> None:
    st.markdown(
        "A planner runs this plant: each tick, about an hour, it schedules the customers' orders "
        "on the machines, and the plant works them. **Step** and **Start** in the sidebar move "
        "the clock."
    )
    st.markdown(
        "Ask Claude about the plant, or have something changed, such as “Make job J12 next on its "
        "machine”. The planner then works around it. A message doesn't move the clock. Only "
        "messages are billed to your Claude account."
    )
    columns = st.columns(len(SUGGESTIONS))
    for column, suggestion in zip(columns, SUGGESTIONS, strict=True):
        column.button(suggestion, on_click=send, args=(suggestion,), width="stretch")


# --- Page -----------------------------------------------------------------------


def main() -> None:
    """Draw the page. Streamlit runs the launcher, and so this, on every interaction outside the
    fragments."""
    st.set_page_config(
        page_title="Digital Factory",
        page_icon=":material/factory:",
        initial_sidebar_state=SIDEBAR_WIDTH,
    )
    st.title("Digital Factory")
    st.caption("A planner runs an emulated plant, and Claude answers and does what you ask.")
    if not ready():
        return
    now = st.session_state.worker.published
    st.session_state.drawn_for = _needs(now)
    st.chat_input(
        "Message Claude", key="chat_text", on_submit=send, disabled=now.failure is not None
    )
    every = _interval(now)
    with st.sidebar:
        st.fragment(draw_sidebar, run_every=every)()
    st.fragment(draw_chat, run_every=every)()
    time.sleep(SENDING)
