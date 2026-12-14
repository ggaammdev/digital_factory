"""Chat UI for the Autonomous Factory Manager.

Run with:

    streamlit run app.py

Each browser session gets its own factory and conversation. The chat panel
streams Claude's replies and shows every tool call it makes; the sidebar shows
the factory's live state after every turn.
"""

import base64
import json
import os
import re
import uuid

import altair as alt
import pandas as pd
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import REFUSAL_TEXT, FactoryAgent, has_compaction, is_refusal
from main import load_system_instruction
from state_engine import FactoryState
from tools import AFMTools

INSTRUCTION_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "system_instruction.txt")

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
    "warning": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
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
    labels = {
        "start_job": f"Start job {order} · {md_literal(args.get('qty', '?'))} units",
        "cancel_job": f"Cancel job {order}",
        "repair_machine": "Repair the machine",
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
    """A fresh factory, agent and conversation for this browser session."""
    state = FactoryState()
    instruction = load_system_instruction(INSTRUCTION_PATH)
    st.session_state.factory = state
    st.session_state.agent = FactoryAgent(AFMTools(state), instruction)
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.starting_cash = state.cash_balance
    st.session_state.cash_history = [(state.factory_clock, state.cash_balance)]
    st.session_state.cash_delta = None
    st.session_state.inventory_delta = None
    st.session_state.turn_errors = {}
    st.session_state.pending = None


def queue_prompt(text: str = None) -> None:
    """Called when a message is sent; the turn runs on the next script run."""
    st.session_state.pending = text if text is not None else st.session_state.chat_text


# --- Chat -----------------------------------------------------------------------


def render_turn_parts(ai_messages, tool_results) -> None:
    """Claude's side of one turn: its text and a step for each tool call."""
    for message in ai_messages:
        if has_compaction(message):
            st.caption(COMPACTION_NOTE)
        if is_refusal(message):
            st.warning(REFUSAL_TEXT, icon=":material/block:")
            continue
        if message.text:
            st.markdown(md(message.text))
        for call in message.tool_calls:
            result = tool_results.get(call["id"])
            failed = result is not None and result.status == "error"
            with st.status(
                describe_tool(call["name"], call["args"]) + (" · failed" if failed else ""),
                state="error" if failed else "complete",
            ):
                if call["args"]:
                    st.caption("Input")
                    st.code(json.dumps(call["args"]), language="json", wrap_lines=True)
                if result is not None:
                    show_tool_result(result.text, failed)


def render_history(messages) -> None:
    tool_results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    turns = []
    for message in messages:
        if isinstance(message, HumanMessage):
            turns.append((message, []))
        elif isinstance(message, AIMessage) and turns:
            turns[-1][1].append(message)

    for user_message, ai_messages in turns:
        with st.chat_message("user"):
            st.markdown(md(user_message.text))
        error = st.session_state.turn_errors.get(user_message.id)
        if ai_messages or error:
            with st.chat_message("assistant"):
                render_turn_parts(ai_messages, tool_results)
                if error:
                    st.error(f"The turn failed: {error}", icon=":material/error:")


def run_turn(prompt: str) -> None:
    """Send one message and render Claude's reply live as it streams in."""
    state = st.session_state.factory
    cash_before, inventory_before = state.cash_balance, state.inventory
    message_id = str(uuid.uuid4())

    with st.chat_message("user"):
        st.markdown(md(prompt))

    with st.chat_message("assistant"):
        text_slot, text = None, ""
        steps = {}
        thinking = st.empty()
        thinking.caption("Thinking…")
        for event in st.session_state.agent.stream_message(
            prompt, session_id=st.session_state.session_id, message_id=message_id
        ):
            thinking.empty()
            if event.kind == "text":
                if text_slot is None:
                    text_slot, text = st.empty(), ""
                text += event.text
                text_slot.markdown(md(text))
            elif event.kind == "tool_call":
                text_slot = None  # later text goes below this step
                label = describe_tool(event.tool_name, event.tool_args)
                step = st.status(label, state="running")
                steps[event.tool_call_id] = (step, label)
                if event.tool_args:
                    with step:
                        st.caption("Input")
                        st.code(json.dumps(event.tool_args), language="json", wrap_lines=True)
            elif event.kind == "tool_result" and event.tool_call_id in steps:
                step, label = steps[event.tool_call_id]
                with step:
                    show_tool_result(event.text, event.is_error)
                if event.is_error:
                    step.update(label=f"{label} · failed", state="error")
                else:
                    step.update(state="complete")
            elif event.kind == "compaction":
                text_slot = None  # later text goes below the note
                st.caption(COMPACTION_NOTE)
            elif event.kind == "refusal":
                if text_slot is not None:
                    text_slot.empty()  # a refused reply's partial text is discarded
                st.warning(event.text, icon=":material/block:")
            elif event.kind == "error":
                st.session_state.turn_errors[message_id] = event.text
                st.error(f"The turn failed: {event.text}", icon=":material/error:")
        thinking.empty()

    if state.factory_clock > st.session_state.cash_history[-1][0]:
        st.session_state.cash_history.append((state.factory_clock, state.cash_balance))
    st.session_state.cash_delta = state.cash_balance - cash_before
    st.session_state.inventory_delta = state.inventory - inventory_before


def render_welcome() -> None:
    st.markdown(
        "Ask about the factory or tell it what to do. Every message moves the "
        "clock on one tick (about an hour); a job takes 5 ticks to finish and sell."
    )
    columns = st.columns(len(SUGGESTIONS))
    for column, suggestion in zip(columns, SUGGESTIONS):
        column.button(
            suggestion,
            on_click=queue_prompt,
            args=(suggestion,),
            width="stretch",
            disabled=bool(st.session_state.pending),
        )


# --- Sidebar --------------------------------------------------------------------


def render_health_meter(health: float) -> None:
    colors = theme()
    if health >= HEALTH_WARNING:
        color, icon, status = colors["accent"], "ok", "Running normally"
    elif health >= HEALTH_CRITICAL:
        color, icon, status = WARNING, "warning", "Wearing down: plan a repair ($200)"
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
    st.html(
        f"""
        <div style="font-size:0.875rem">
          <div style="display:flex;justify-content:space-between;margin-bottom:6px">
            <span>Machine health</span><strong>{health:.0f}%</strong>
          </div>
          <div role="meter" aria-label="Machine health" aria-valuemin="0"
               aria-valuemax="100" aria-valuenow="{health:.0f}"
               style="height:8px;border-radius:4px;background:rgba({r},{g},{b},0.22);overflow:hidden">
            <div style="width:{max(0.0, min(health, 100.0))}%;height:100%;border-radius:4px;background:{color}"></div>
          </div>
          <div style="display:flex;align-items:center;gap:6px;margin-top:6px">
            <img src="{icon_src}" width="14" height="14" alt="">
            <span style="opacity:0.8">{status}</span>
          </div>
        </div>
        """
    )


def render_jobs(state: FactoryState) -> None:
    st.markdown("**Active jobs**")
    if not state.active_jobs:
        st.caption("No jobs running.")
        return
    jobs = pd.DataFrame(
        [
            {
                "Order": job["id"],
                "Units": job["qty"],
                "Ticks left": job["duration"],
                "Cost": job["cost"],
            }
            for job in state.active_jobs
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
        st.caption("The chart starts after your first message.")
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
    line =base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round", color=colors["accent"])
    crosshair = base.mark_rule(strokeWidth=1, color=colors["ink2"]).encode(
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0))
    )
    hover_points = (
        base.mark_circle(size=80, color=colors["accent"], stroke=colors["surface"], strokeWidth=2, opacity=1)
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
        .mark_circle(size=80, color=colors["accent"], stroke=colors["surface"], strokeWidth=2, opacity=1)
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


def render_sidebar() -> None:
    state = st.session_state.factory
    with st.sidebar:
        st.header("Factory")
        tick, shift = st.columns(2)
        tick.metric(
            "Tick",
            state.factory_clock,
            help="One tick is about an hour. The clock moves on one tick per message.",
        )
        shift.metric("Shift", state.current_shift.title())

        cash, inventory = st.columns(2)
        cash_delta = st.session_state.cash_delta
        inventory_delta = st.session_state.inventory_delta
        cash.metric(
            "Cash",
            money(state.cash_balance),
            delta=signed_money(cash_delta) if cash_delta else None,
            help=f"${state.cash_balance:,.2f}. The change is since your last message.",
        )
        inventory.metric(
            "Inventory",
            f"{state.inventory} units",
            delta=f"+{inventory_delta}" if inventory_delta else None,
            delta_color="off",
            help="Units produced so far. The change is since your last message.",
        )

        render_health_meter(state.machine_health)
        render_jobs(state)
        render_cash_chart()

        st.divider()
        st.caption(f"Model: {st.session_state.agent.model_name}")
        st.button(
            "New session",
            icon=":material/restart_alt:",
            on_click=start_new_session,
            disabled=bool(st.session_state.pending),
            help="Start over with a new factory and an empty conversation.",
        )


# --- Page -----------------------------------------------------------------------

st.set_page_config(page_title="Factory Manager", page_icon=":material/factory:")

if "agent" not in st.session_state:
    start_new_session()

st.title("Autonomous Factory Manager")

# While a turn runs the inputs are disabled, so a second message can't
# interrupt it halfway through.
st.chat_input(
    "Message the factory manager",
    key="chat_text",
    on_submit=queue_prompt,
    disabled=bool(st.session_state.pending),
)

render_sidebar()

history = st.session_state.agent.history(session_id=st.session_state.session_id)
if history:
    render_history(history)
elif not st.session_state.pending:
    render_welcome()

if st.session_state.pending:
    prompt = st.session_state.pending
    try:
        run_turn(prompt)
    finally:
        st.session_state.pending = None
    st.rerun()  # redraw with the inputs enabled and the sidebar up to date
