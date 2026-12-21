"""Chat UI for Digital Factory.

Run with:

    streamlit run app.py

Each browser session gets its own emulated plant and conversation. In
supervised mode a person's messages drive the agent: the chat panel streams
Claude's replies and shows every tool call it makes, and the sidebar shows the
factory's current state after every turn. On autopilot the loop is closed:
Claude runs the factory on its own, one turn per tick, until the ticks run out
or it's stopped. A tick whose turn fails is run by the fallback rule, shown in
the chat as a step of its own.
"""

import base64
import json
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field

import altair as alt
import pandas as pd
import streamlit as st

from digital_factory.v1.agent.autopilot import (
    DEFAULT_FALLBACK,
    ClosedLoop,
    closed_loop_stop_reason,
    closed_loop_tick,
)
from digital_factory.v1.agent.control import (
    AUTOPILOT_ID_PREFIX,
    AgentEvent,
    FactoryAgent,
    Turn,
    autopilot_message_id,
    load_system_instruction,
)
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.decision_log import DecisionLog
from digital_factory.v1.evaluation.metrics import compute
from digital_factory.v1.plant.config import DEFAULT_CONFIG_PATH, PlantConfig, load, plural
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.history import History
from digital_factory.v1.plant.interface import Snapshot, product_sales
from digital_factory.v1.policies.rules import POLICIES

# The plant's history and the decision log, in the working directory.
DB_PATH = "factory.db"

# The environment variable that names the plant's config file.
CONFIG_VARIABLE = "DIGITAL_FACTORY_CONFIG"

# Each autopilot tick is a billed Claude turn, so a run is capped.
DEFAULT_AUTOPILOT_TICKS = 10
MAX_AUTOPILOT_TICKS = 50

# The benchmark rule that runs an autopilot tick whose turn failed.
FALLBACK_RULE = POLICIES[DEFAULT_FALLBACK]

COMPACTION_NOTE = (
    "The conversation had grown long, so Claude summarized the earlier messages "
    "and works from that summary now. They are still shown here."
)

SUGGESTIONS = [
    "What's the factory status?",
    "Start a job for 5 units",
    "Decide the next job",
]

# Machine health thresholds for the meter.
HEALTH_WARNING = 50
HEALTH_CRITICAL = 25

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
    """Escape `$` so Streamlit's Markdown doesn't read prices as LaTeX math."""
    return text.replace("$", r"\$")


def md_literal(text: str) -> str:
    """Escape every Markdown character, for values the model chose (order IDs)."""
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


def describe_tool(name: str, args: dict) -> str:
    """A short, readable label for a tool call."""
    order = md_literal(args.get("order_id", "?"))
    product = f" of {md_literal(args['product'])}" if args.get("product") else ""
    machine = f" on {md_literal(args['machine'])}" if args.get("machine") else ""
    labels = {
        "start_job": f"Start job {order} · {md_literal(args.get('qty', '?'))} units"
        + product
        + machine,
        "cancel_job": f"Cancel job {order}",
        "repair_machine": f"Repair {md_literal(args['machine'])}"
        if args.get("machine")
        else "Repair the machine",
        "change_shift": "Change shift",
        "get_status": "Check factory status",
        "get_financials": "Check financials",
        "get_market_forecast": "Get market forecast",
        "log_issue": f"Log issue · {md_literal(args.get('category', '?'))}",
    }
    return labels.get(name, md_literal(name))


def show_tool_result(text: str, is_error: bool) -> None:
    try:
        json.loads(text)
        language = "json"
    except ValueError:
        language = None
    st.caption("Error" if is_error else "Result")
    st.code(text, language=language, wrap_lines=True)


def theme() -> dict:
    """Chart colors for the current light or dark theme."""
    if st.context.theme.type == "dark":
        return {"accent": "#338ced", "surface": "#21201d", "ink2": "#9c9c9c"}
    return {"accent": "#257de0", "surface": "#f8f8f7", "ink2": "#666666"}


# --- Session --------------------------------------------------------------------


def start_new_session() -> None:
    """A fresh factory, agent and conversation for this browser session.

    The plant gets a new random seed, so each session faces its own demand.
    Its config file is DIGITAL_FACTORY_CONFIG, or configs/simple.toml.
    """
    config = load(os.environ.get(CONFIG_VARIABLE) or DEFAULT_CONFIG_PATH)
    plant = EmulatedPlant(config=config, history=History(DB_PATH))
    instruction = load_system_instruction(plant)
    snapshot = plant.snapshot()
    st.session_state.plant = plant
    st.session_state.agent = FactoryAgent(
        PlantTools(plant), instruction, decisions=DecisionLog(DB_PATH)
    )
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.starting_cash = snapshot.cash
    st.session_state.cash_history = [(snapshot.tick, snapshot.cash)]
    st.session_state.cash_delta = None
    st.session_state.inventory_delta = None
    st.session_state.turn_errors = {}
    st.session_state.fallback_steps = {}  # message id of a failed turn -> the fallback's note
    st.session_state.pending = None  # a person's message waiting to be sent
    st.session_state.turn = None  # the TurnRun in progress
    st.session_state.autopilot = None  # {"step", "total", "stop", "loop"} while it runs
    st.session_state.autopilot_result = None  # how the last autopilot run ended


def busy() -> bool:
    """Whether a turn is queued or running, or the autopilot is on.

    The inputs are disabled while busy, so a second message can't interrupt
    a turn or interleave with the autopilot's.
    """
    ss = st.session_state
    return bool(ss.pending) or ss.turn is not None or ss.autopilot is not None


def queue_prompt(text: str | None = None) -> None:
    """Called when a message is sent; the turn runs on the next script run."""
    st.session_state.pending = text if text is not None else st.session_state.chat_text


def start_autopilot() -> None:
    total = int(st.session_state.autopilot_ticks)
    try:
        st.session_state.plant.check_run(total)  # demand from a file ends at its last row
    except ValueError as error:
        st.session_state.autopilot_result = f"Not started: {error}"
        return
    loop = ClosedLoop(session_id=st.session_state.session_id)
    st.session_state.autopilot = {"step": 0, "total": total, "stop": False, "loop": loop}
    st.session_state.autopilot_result = None


def end_autopilot(result: str) -> None:
    st.session_state.autopilot = None
    st.session_state.autopilot_result = result


def stop_autopilot() -> None:
    autopilot = st.session_state.autopilot
    if autopilot is None:
        return
    if st.session_state.turn is None:
        # Between ticks, nothing is running: stop now.
        end_autopilot(f"Stopped by you after {autopilot['step']} of {autopilot['total']} ticks.")
    else:
        autopilot["stop"] = True  # the tick in progress finishes first


# --- Turns ----------------------------------------------------------------------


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

    prompt: str
    message_id: str
    turns_before: list[Turn]  # the session before this turn, drawn above it
    cash_before: float
    inventory_before: int
    events: list = field(default_factory=list)
    done: threading.Event = field(default_factory=threading.Event)

    @property
    def autopilot(self) -> bool:
        return self.message_id.startswith(AUTOPILOT_ID_PREFIX)


def total_stock(snapshot: Snapshot) -> int:
    return sum(snapshot.stock.values())


def start_turn(prompt: str, message_id: str, events: Iterator[AgentEvent]) -> TurnRun:
    """Start the turn that `prompt` starts, its steps being `events`, in a worker thread.

    `events` is a generator that only runs once the worker iterates it.
    """
    ss = st.session_state
    snapshot = ss.plant.snapshot()
    run = TurnRun(
        prompt,
        message_id,
        ss.agent.turns(session_id=ss.session_id),
        snapshot.cash,
        total_stock(snapshot),
    )

    def work() -> None:  # no Streamlit calls in here: it isn't the script's thread
        # stream_message reports any failure of the turn as an "error" event.
        try:
            for event in events:
                run.events.append(event)
        finally:
            run.done.set()

    threading.Thread(target=work, name="factory-turn", daemon=True).start()
    ss.turn = run
    return run


def start_next_turn() -> TurnRun | None:
    """Start the turn that is due, if any: a person's message, or the next autopilot tick."""
    ss = st.session_state
    if ss.pending:
        prompt, ss.pending, message_id = ss.pending, None, str(uuid.uuid4())
        events = ss.agent.stream_message(prompt, session_id=ss.session_id, message_id=message_id)
        return start_turn(prompt, message_id, events)
    autopilot = ss.autopilot
    if autopilot is not None and not autopilot["stop"] and autopilot["step"] < autopilot["total"]:
        autopilot["step"] += 1
        step, total, loop = autopilot["step"], autopilot["total"], autopilot["loop"]
        message_id = autopilot_message_id()
        events = closed_loop_tick(ss.agent, step, total, FALLBACK_RULE, loop, message_id)
        return start_turn(loop.prompt(step, total), message_id, events)
    if autopilot is not None:
        # No tick is due (finish_turn normally ends the run first): don't stay busy.
        end_autopilot(f"Stopped after {autopilot['step']} of {autopilot['total']} ticks.")
    return None


def finish_turn(run: TurnRun) -> None:
    """Record a finished turn's outcome, and stop the autopilot if it's time."""
    ss = st.session_state
    snapshot = ss.plant.snapshot()
    errors = [event.text for event in run.events if event.kind == "error"]
    if errors:
        ss.turn_errors[run.message_id] = errors[-1]
    fallbacks = [event.text for event in run.events if event.kind == "fallback"]
    if fallbacks:
        ss.fallback_steps[run.message_id] = fallbacks[-1]
    if snapshot.tick > ss.cash_history[-1][0]:
        ss.cash_history.append((snapshot.tick, snapshot.cash))
    ss.cash_delta = snapshot.cash - run.cash_before
    ss.inventory_delta = total_stock(snapshot) - run.inventory_before
    ss.turn = None

    autopilot = ss.autopilot
    if autopilot is None or not run.autopilot:
        return
    step, total = autopilot["step"], autopilot["total"]
    reason = closed_loop_stop_reason(ss.agent, autopilot["loop"], run.events)
    if reason:
        end_autopilot(f"Stopped after {step} of {total} ticks: {reason}.")
    elif autopilot["stop"]:
        end_autopilot(f"Stopped by you after {step} of {total} ticks.")
    elif step >= total:
        end_autopilot(f"Finished all {total} ticks.")


# --- Chat -----------------------------------------------------------------------


def render_tool_step(call: AgentEvent, result: AgentEvent | None) -> None:
    """A finished tool call: its input and, if it has one, its result."""
    failed = result is not None and result.is_error
    with st.status(
        describe_tool(call.tool_name, call.tool_args) + (" · failed" if failed else ""),
        state="error" if failed else "complete",
    ):
        if call.tool_args:
            st.caption("Input")
            st.code(json.dumps(call.tool_args), language="json", wrap_lines=True)
        if result is not None:
            show_tool_result(result.text, failed)


def render_turn_parts(events: list[AgentEvent]) -> None:
    """Claude's side of one turn: its text and a step for each tool call."""
    results = {event.tool_call_id: event for event in events if event.kind == "tool_result"}
    for event in events:
        if event.kind == "compaction":
            st.caption(COMPACTION_NOTE)
        elif event.kind == "refusal":
            st.warning(event.text, icon=":material/block:")
        elif event.kind == "text" and event.text:
            st.markdown(md(event.text))
        elif event.kind == "tool_call":
            render_tool_step(event, results.get(event.tool_call_id))


def render_prompt(text: str, autopilot: bool) -> None:
    """The message that started a turn: a person's, or the autopilot's."""
    if autopilot:
        with st.chat_message("autopilot", avatar=":material/autorenew:"):
            st.caption(md(text))
    else:
        with st.chat_message("user"):
            st.markdown(md(text))


def render_fallback(note: str) -> None:
    """A tick the fallback rule ran because the agent's turn failed: a step of its own."""
    with st.chat_message("fallback", avatar=":material/rule:"):
        st.caption(
            md(f"The turn failed, so the fallback rule {FALLBACK_RULE.name} ran this tick: {note}")
        )


def render_history(turns: list[Turn]) -> None:
    for turn in turns:
        render_prompt(turn.prompt, turn.autopilot)
        error = st.session_state.turn_errors.get(turn.message_id)
        if turn.events or error:
            with st.chat_message("assistant"):
                # Stands in for the live view's "Thinking…" slot. With the same
                # layout, redrawing a turn replaces its live elements one for
                # one; otherwise Streamlit keeps the leftover one on screen,
                # faded, until the script run ends, which on autopilot is a
                # whole tick later.
                st.empty()
                render_turn_parts(turn.events)
                if error:
                    st.error(f"The turn failed: {error}", icon=":material/error:")
        fallback = st.session_state.fallback_steps.get(turn.message_id)
        if fallback is not None:
            render_fallback(fallback)


class LiveTurnView:
    """Draws a turn's events in the assistant's chat bubble as they arrive."""

    def __init__(self):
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
            st.error(f"The turn failed: {event.text}", icon=":material/error:")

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
        if event.tool_args:
            with step:
                st.caption("Input")
                st.code(json.dumps(event.tool_args), language="json", wrap_lines=True)

    def draw_tool_result(self, event: AgentEvent) -> None:
        step, label = self.steps[event.tool_call_id]
        with step:
            show_tool_result(event.text, event.is_error)
        if event.is_error:
            step.update(label=f"{label} · failed", state="error")
        else:
            step.update(state="complete")


def render_live_turn(run: TurnRun) -> None:
    """Draw a running turn as its events arrive, until it is over."""
    render_prompt(run.prompt, run.autopilot)
    with st.chat_message("assistant"):
        view = LiveTurnView()
        thinking = st.empty()
        thinking.caption("Thinking…")
        seen = 0
        while True:
            finished = run.done.is_set()  # checked first, so no event after it is missed
            events = run.events[seen:]
            seen += len(events)
            for event in events:
                thinking.empty()
                view.draw(event)
            if finished:
                break
            if not events:
                time.sleep(0.05)
        thinking.empty()
    for event in run.events:
        if event.kind == "fallback":  # it comes last, once the turn is over
            render_fallback(event.text)


def job_length(config: PlantConfig) -> str:
    """How long a job takes, in words: '5 ticks', or '4 to 7 ticks' across products."""
    durations = [product.job_duration for product in config.products]
    if min(durations) == max(durations):
        return plural(durations[0], "tick")
    return f"{min(durations)} to {max(durations)} ticks"


def render_welcome() -> None:
    length = job_length(st.session_state.plant.config)
    st.markdown(
        "Ask about the factory or tell it what to do. Every message moves the "
        f"clock on one tick (about an hour). A job takes {length}, and then its units "
        "sell as far as demand allows, while running costs are due every tick. "
        "Or start the autopilot in the sidebar, and Claude runs the factory on its own."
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


def render_health_meter(
    health: float, repair_cost: float, label: str = "Machine health", broken: bool = False
) -> None:
    colors = theme()
    if broken:
        color, icon, status = CRITICAL, "critical", "Broken down: repair it to resume its jobs"
    elif health >= HEALTH_WARNING:
        color, icon, status = colors["accent"], "ok", "Running normally"
    elif health >= HEALTH_CRITICAL:
        color, icon, status = WARNING, "warning", f"Wearing down: plan a repair (${repair_cost:g})"
    elif health > 0:
        color, icon, status = CRITICAL, "critical", "Repair needed soon"
    else:
        color, icon, status = CRITICAL, "critical", "Broken: repair before starting jobs"
    r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    # st.html strips inline <svg>, so the icon goes in as an image.
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="2.5" stroke-linecap="round" '
        f'stroke-linejoin="round">{ICONS[icon]}</svg>'
    )
    icon_src = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    width = max(0.0, min(health, 100.0))
    st.html(
        f"""
        <div style="font-size:0.875rem">
          <div style="display:flex;justify-content:space-between;margin-bottom:6px">
            <span>{label}</span><strong>{health:.0f}%</strong>
          </div>
          <div role="meter" aria-label="{label}" aria-valuemin="0"
               aria-valuemax="100" aria-valuenow="{health:.0f}"
               style="height:8px;border-radius:4px;background:rgba({r},{g},{b},0.22);overflow:hidden">
            <div style="width:{width}%;height:100%;border-radius:4px;background:{color}"></div>
          </div>
          <div style="display:flex;align-items:center;gap:6px;margin-top:6px">
            <img src="{icon_src}" width="14" height="14" alt="">
            <span style="opacity:0.8">{status}</span>
          </div>
        </div>
        """
    )


def storage_costs(config: PlantConfig) -> str:
    """What stock costs to store, in words, for the Stock tile's help."""
    if len(config.products) == 1:
        return f"Each costs ${config.products[0].holding_cost_per_tick:g} per tick to store."
    costs = ", ".join(f"${p.holding_cost_per_tick:g} for {p.name}" for p in config.products)
    return f"Each unit costs so much per tick to store: {costs}."


def last_tick_text(snapshot: Snapshot) -> str:
    """What the last tick sold and cost, in a sentence (before Markdown escaping)."""
    last = snapshot.last_tick
    costs = f"Costs ${last['running_cost'] + last['holding_cost']:,.0f}."
    if "products" not in last:  # a plant with one product and one machine
        return (
            f"Last tick: sold {last['units_sold']} of {last['demand']} units wanted "
            f"at ${last['price']:,.2f}, for ${last['revenue']:,.0f}. {costs}"
        )
    sold = ", ".join(
        f"{sale['units_sold']} of {sale['demand']} {name} wanted at ${sale['price']:,.2f}"
        for name, sale in product_sales(snapshot).items()
    )
    return f"Last tick: sold {sold}, for ${last['revenue']:,.0f}. {costs}"


def percent(value: float | None) -> str:
    return "–" if value is None else f"{value:.0f}%"


def render_metric_tiles(snapshot: Snapshot) -> None:
    """Operational metrics of this session so far, from the plant's history."""
    # The history file is shared with earlier sessions, which also started at
    # tick 0: only the ticks this session has reached are its own.
    metrics = compute(DB_PATH, until_tick=snapshot.tick)
    st.markdown("**This session so far**")
    # Two tiles a row, as above: a third of the sidebar would cut their labels short.
    met, utilization = st.columns(2)
    met.metric(
        "Met demand",
        percent(metrics.met_demand_pct),
        help=f"Units sold out of units wanted: {metrics.units_sold} of {metrics.units_demanded}.",
    )
    utilization.metric(
        "Line utilization",
        percent(metrics.line_utilization_pct),
        help="The share of the line's capacity in use, averaged over the ticks.",
    )
    throughput, _ = st.columns(2)
    throughput.metric(
        "Throughput",
        "–" if metrics.throughput is None else f"{metrics.throughput:.1f}",
        help="Units finished per tick.",
    )


def render_health_meters(snapshot: Snapshot, config: PlantConfig) -> None:
    """A health meter per machine; a plant with one calls it the machine's."""
    repair_costs = {machine.name: machine.repair_cost for machine in config.machines}
    for machine in snapshot.machines:
        label = "Machine health" if len(snapshot.machines) == 1 else f"{machine.name} health"
        render_health_meter(machine.health, repair_costs[machine.name], label, machine.broken)


def render_jobs(snapshot: Snapshot, config: PlantConfig) -> None:
    """Units in production on each machine, and the jobs; a plant that names its machines and
    products shows each job's."""
    st.markdown("**Production**")
    for machine in snapshot.machines:
        named = "" if len(snapshot.machines) == 1 else f"{machine.name}: "
        st.caption(f"{named}{machine.in_production} of {machine.capacity} units in production.")
    if not snapshot.jobs:
        return
    jobs = pd.DataFrame(
        [
            {
                "Order": job.id,
                **({} if config.one_of_each else {"Product": job.product, "Machine": job.machine}),
                "Units": job.qty,
                "Ticks left": job.ticks_left,
                "Cost": job.cost,
            }
            for job in snapshot.jobs
        ]
    )
    st.dataframe(
        jobs,
        hide_index=True,
        width="stretch",
        column_config={"Cost": st.column_config.NumberColumn(format="dollar")},
    )


def render_cash_chart() -> None:
    st.markdown("**Cash over time**")
    history = st.session_state.cash_history
    if len(history) < 2:
        st.caption("The chart starts after the first turn.")
        return

    colors = theme()
    starting_cash = st.session_state.starting_cash
    st.caption(f"The dashed line is the starting cash, {money(starting_cash)}.")
    data = pd.DataFrame(history, columns=["Tick", "Cash"])
    data["Since start"] = data["Cash"] - starting_cash
    x = alt.X("Tick:Q", title="Tick", axis=alt.Axis(format="d", tickMinStep=1, grid=False))
    y = alt.Y(
        "Cash:Q",
        title=None,
        scale=alt.Scale(zero=False, nice=True),
        axis=alt.Axis(format="$,.0f", tickCount=4, domain=False, ticks=False),
    )
    hover = alt.selection_point(
        fields=["Tick"], nearest=True, on="pointerover", clear="pointerout", empty=False
    )
    base = alt.Chart(data).encode(x=x, y=y)

    # The starting-cash line is named in the caption above: a label on the
    # line itself would collide with the cash line wherever it crosses.
    start_rule = (
        alt.Chart(pd.DataFrame({"Cash": [starting_cash]}))
        .mark_rule(strokeWidth=1.5, strokeDash=[6, 4], color=colors["ink2"])
        .encode(y="Cash:Q")
    )
    line = base.mark_line(
        strokeWidth=2, strokeCap="round", strokeJoin="round", color=colors["accent"]
    )
    crosshair = base.mark_rule(strokeWidth=1, color=colors["ink2"]).encode(
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0))
    )
    hover_points = (
        base.mark_circle(
            size=80, color=colors["accent"], stroke=colors["surface"], strokeWidth=2, opacity=1
        )
        .encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[
                alt.Tooltip("Cash:Q", title="Cash", format="$,.2f"),
                alt.Tooltip("Since start:Q", title="Since start", format="+$,.2f"),
                alt.Tooltip("Tick:Q", title="Tick"),
            ],
        )
        .add_params(hover)
    )
    end_dot = (
        alt.Chart(data.tail(1))
        .mark_circle(
            size=80, color=colors["accent"], stroke=colors["surface"], strokeWidth=2, opacity=1
        )
        .encode(x=x, y=y)
    )
    chart = alt.layer(start_rule, line, crosshair, end_dot, hover_points).properties(height=180)
    st.altair_chart(chart, width="stretch")
    with st.expander("Cash by tick"):
        st.dataframe(
            data,
            hide_index=True,
            width="stretch",
            column_config={
                "Cash": st.column_config.NumberColumn(format="dollar"),
                "Since start": st.column_config.NumberColumn(format="dollar"),
            },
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
            ss.autopilot_result
            or "Claude runs the factory on its own, one turn per tick, until the "
            "ticks run out or you stop it. If a turn fails, the fallback rule "
            f"{FALLBACK_RULE.name} runs that tick."
        )
        return

    step, total = autopilot["step"], autopilot["total"]
    st.progress((step - 1) / total, text=f"Running tick {step} of {total}")
    st.button(
        "Stop",
        icon=":material/stop:",
        on_click=stop_autopilot,
        disabled=autopilot["stop"],
        width="stretch",
        help="Stops once the current tick is over, so no turn is left half done.",
    )
    if autopilot["stop"]:
        st.caption("Stopping once this tick is over.")


def render_sidebar() -> None:
    plant = st.session_state.plant
    snapshot, config = plant.snapshot(), plant.config
    with st.sidebar:
        render_autopilot_controls()

        st.header("Factory")
        tick, shift = st.columns(2)
        tick.metric(
            "Tick",
            snapshot.tick,
            help="One tick is about an hour. The clock moves on one tick per turn.",
        )
        shift.metric("Shift", snapshot.shift.title())

        cash, inventory = st.columns(2)
        cash_delta = st.session_state.cash_delta
        inventory_delta = st.session_state.inventory_delta
        cash.metric(
            "Cash",
            money(snapshot.cash),
            delta=signed_money(cash_delta) if cash_delta else None,
            help=f"${snapshot.cash:,.2f}. The change is over the last turn.",
        )
        inventory.metric(
            "Stock",
            f"{total_stock(snapshot)} units",
            delta=f"{inventory_delta:+d}" if inventory_delta else None,
            delta_color="off",
            help=(
                f"Finished units waiting to sell. {storage_costs(config)} "
                "The change is over the last turn."
            ),
        )
        if len(snapshot.stock) > 1:
            st.caption("Stock: " + ", ".join(f"{n} {name}" for name, n in snapshot.stock.items()))
        last = snapshot.last_tick
        if last:
            st.caption(md(last_tick_text(snapshot)))

        render_health_meters(snapshot, config)
        render_jobs(snapshot, config)
        render_metric_tiles(snapshot)
        render_cash_chart()

        st.divider()
        st.caption(f"Model: {st.session_state.agent.model_name}")
        st.caption(
            f"Seed: {plant.seed}",
            help="The seed fixes the plant's demand and prices. A new session picks a new one.",
        )
        st.button(
            "New session",
            icon=":material/restart_alt:",
            on_click=start_new_session,
            disabled=busy(),
            help="Start over with a new factory and an empty conversation.",
        )


# --- Page -----------------------------------------------------------------------


def main() -> None:
    """Draw the page. Streamlit runs the launcher, and so this, on every interaction."""
    st.set_page_config(page_title="Digital Factory", page_icon=":material/factory:")

    if "autopilot" not in st.session_state:
        start_new_session()

    # A turn left running by an earlier script run carries on; otherwise the turn
    # that is due starts now, before the sidebar is drawn so that it shows it.
    run = st.session_state.turn or start_next_turn()

    st.title("Digital Factory")

    st.chat_input(
        "Message the factory manager", key="chat_text", on_submit=queue_prompt, disabled=busy()
    )

    render_sidebar()

    turns = (
        run.turns_before
        if run
        else st.session_state.agent.turns(session_id=st.session_state.session_id)
    )
    if turns:
        render_history(turns)
    elif run is None and not busy():
        render_welcome()

    if run is not None:
        render_live_turn(run)
        finish_turn(run)
        st.rerun()  # redraw the sidebar, and start the next autopilot tick if one is due
