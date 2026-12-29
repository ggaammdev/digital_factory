"""The chat page's sidebar: the autopilot, the plant's totals and tables, and the jobs that a
person locked or holds.

It draws what the page's worker published (`ui/worker.py`) and nothing else. Its
buttons ask the worker. While the plant runs it is drawn again and again, so its
sections are in a container each: a line more or less in one doesn't move the
next ones, which Streamlit would then build anew.
"""

import base64
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from digital_factory.agent.answers import State
from digital_factory.agent.operator_answers import placed_jobs
from digital_factory.plant.config import plural
from digital_factory.plant.interface import JobView, MachineView, OrderView
from digital_factory.plant.summary import is_at_risk, is_late
from digital_factory.policies.loop import MAX_AUTOPILOT_TICKS
from digital_factory.policies.registry import RL_PLANNER
from digital_factory.ui.formatting import md_literal, money, percent, signed_money, stock_cover
from digital_factory.ui.session import NO_POLICY
from digital_factory.ui.worker import Published, View, Worker

DEFAULT_AUTOPILOT_TICKS = 20

TABLE_ROWS = 20  # where the tables are cut, so that the page stays quick on a large plant

# How long a click waits for what it asked for: most of it is done at once, and then the page shows
# what came of it without another redraw.
CLICK_SECONDS = 0.2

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


@dataclass(frozen=True)
class About:
    """What stays the same through a session."""

    plant: str
    seed: int
    planner: str
    model: str
    training: str | None  # the command to train a policy with, if the RL planner has none


def draw(now: Published, about: About, end_session: Callable[[], None]) -> None:
    """The whole sidebar. `end_session` is called by the New session button."""
    state = now.view.state
    with st.container():
        render_autopilot(now)
    with st.container():
        st.header("Plant")
        render_tiles(now.view)
    with st.container():
        render_locks(state, disabled=not _takes_changes(now))
    with st.container():
        render_machines(state)
    with st.container():
        render_orders(state)
    with st.container():
        render_queue(state)
    st.divider()
    render_about(about, state)
    st.button(
        "New session",
        icon=":material/restart_alt:",
        on_click=end_session,
        help="Start over with a new plant and an empty conversation.",
    )


def ask(request: Callable[..., None], *args: Any) -> None:
    """Called by a button: ask the session's worker for something."""
    worker = st.session_state.worker
    request(worker, *args)
    worker.wait(CLICK_SECONDS)


def _takes_changes(now: Published) -> bool:
    """Whether the buttons that move or change the plant can be clicked. While Claude answers the
    plant waits, and a click would seem to do nothing."""
    return not (now.answering or now.failure)


# --- The autopilot --------------------------------------------------------------


def start_autopilot() -> None:
    st.session_state.worker.start(int(st.session_state.autopilot_ticks))


def render_autopilot(now: Published) -> None:
    run, takes_changes = now.run, _takes_changes(now)
    st.header("Autopilot")
    st.number_input(
        "Ticks to run",
        min_value=1,
        max_value=MAX_AUTOPILOT_TICKS,
        value=DEFAULT_AUTOPILOT_TICKS,
        key="autopilot_ticks",
        disabled=now.failure is not None,
        help="A tick is about an hour. The planner and the plant work it without Claude, so it is "
        "free.",
    )
    step, start, pause = st.columns(3)
    step.button(
        "Step",
        icon=":material/skip_next:",
        on_click=ask,
        args=(Worker.step,),
        disabled=run is not None or not takes_changes,
        width="stretch",
        help="Work one tick.",
    )
    start.button(
        "Start",
        icon=":material/play_arrow:",
        on_click=start_autopilot,
        disabled=run is not None or not takes_changes,
        width="stretch",
    )
    pause.button(
        "Pause",
        icon=":material/pause:",
        on_click=ask,
        args=(Worker.pause,),
        disabled=run is None or now.pausing,
        width="stretch",
    )
    if run is not None:
        st.html(
            '<div style="font-size:0.875rem;margin-bottom:8px">'
            f"{run.worked} of {plural(run.asked, 'tick')} worked</div>"
            + bar(100 * run.worked / run.asked, accent())
        )
    if now.answering:
        then = " Then the autopilot pauses." if now.pausing else ""
        st.caption(f"The plant waits while Claude answers.{then}")


# --- The plant's totals ---------------------------------------------------------


def accent() -> str:
    """The page's accent color in its current light or dark theme."""
    return "#338ced" if st.context.theme.type == "dark" else "#257de0"


def bar(filled: float, color: str) -> str:
    """A bar filled to a percentage, as HTML."""
    return (
        f'<div style="height:6px;border-radius:3px;background:{color}38;overflow:hidden">'
        f'<div style="width:{filled:.0f}%;height:100%;background:{color}"></div></div>'
    )


def render_tiles(view: View) -> None:
    """The plant's totals now, and how it has done this session."""
    snapshot, metrics = view.state.snapshot, view.metrics
    tick, cash = st.columns(2)
    tick.metric(
        "Tick",
        snapshot.tick,
        help="The tick that is planned and comes next. One tick is about an hour.",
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


# --- A person's locks and holds -------------------------------------------------


def place(state: State, job: JobView) -> str:
    """A job's place in its machine's queue, and what a person did to it."""
    position = state.positions[job.id]
    if position is not None:
        where = str(position)
    else:
        where = "Paused" if state.machine(job.machine).broken else "Running"
    marks = state.marks(job).strip()
    return f"{where}, {marks}" if marks else where


def render_locks(state: State, disabled: bool) -> None:
    """The jobs a person locked or holds, each with the button that gives it back."""
    st.subheader(
        "Locked and held jobs",
        help="A job you have moved is locked where you put it, until it is made or you drop its "
        "lock. A held job is skipped until you release it. The planner works around both.",
    )
    jobs = placed_jobs(state)
    if not jobs:
        st.caption("No job is locked or held.")
    for job in jobs[:TABLE_ROWS]:
        what, drop, release = st.columns([5, 2, 2.4], vertical_alignment="center")
        running = state.positions[job.id] is None
        where = place(state, job).lower() if running else f"place {place(state, job)}"
        what.markdown(f"**{md_literal(job.id)}** on {md_literal(job.machine)}, {where}")
        if job.id in state.locks:
            drop.button(
                "Drop",
                key=f"drop-{job.id}",
                on_click=ask,
                args=(Worker.drop_lock, job.id),
                disabled=disabled,
                width="stretch",
                help="Give the job back to the planner.",
            )
        if job.state == "held":
            release.button(
                "Release",
                key=f"release-{job.id}",
                on_click=ask,
                args=(Worker.release, job.id),
                disabled=disabled,
                width="stretch",
            )
    more_rows(len(jobs), "job")


# --- The tables -----------------------------------------------------------------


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
    """Under a table that was cut, how many more there are."""
    if found > TABLE_ROWS:
        st.caption(f"And {plural(found - TABLE_ROWS, f'more {noun}')}.")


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


def job_row(state: State, job: JobView) -> dict[str, Any]:
    return {
        "Place": place(state, job),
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
        render_table(
            [job_row(state, job) for job in jobs[:TABLE_ROWS]],
            {
                "Place": st.column_config.Column(width=110),  # room for "0, held and locked"
                "Due": st.column_config.Column(alignment="right", width=50),
            },
        )
    else:
        st.caption(f"{chosen} has no job.")
    more_rows(len(jobs), "job")


# --- The session ----------------------------------------------------------------


def render_about(about: About, state: State) -> None:
    kind = ", a reinforcement-learning planner" if about.planner == RL_PLANNER else ""
    st.caption(
        f"Plant {md_literal(about.plant)}, seed {about.seed}. {stock_cover(state.settings) or ''} "
        f"Planner {md_literal(about.planner)}{kind}. Model {md_literal(about.model)}.",
        help="The seed fixes the plant's orders. A new session picks a new one. The stock cover "
        "is how many ticks of expected demand the planner keeps in stock.",
    )
    if about.training:
        st.caption(f"It runs on {md_literal(about.planner)}, since {NO_POLICY}. To train one:")
        st.code(about.training, language="bash", wrap_lines=True)
