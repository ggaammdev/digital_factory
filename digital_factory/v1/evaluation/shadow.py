"""Shadow mode: the agent decides every tick while a benchmark rule runs the plant.

Before the loop is closed, the control logic runs in shadow mode: it computes
its decisions while the plant runs on its existing logic, and the two are
compared. Here a benchmark rule, the driver, stands in for that existing logic.

- `ShadowPlant` wraps the real plant. At the start of each tick it makes a
  throwaway copy of it (`Plant.clone`); the agent reads from the copy and acts
  on it, so nothing reaches the real plant, and its action results say so.
- `run_shadow` runs the two together. Each tick the agent takes its turn on
  the `ShadowPlant`; then the driver decides on the real plant, its actions
  are applied, and the real plant ticks. Each has its own decision rows: the
  agent's in mode `shadow`, with no action applied.
- `compare` reads such a run's decision log and sets the agent's decisions
  against the driver's.

Shadow decisions are never applied, so their outcomes aren't measured: the
plant's metrics of a shadow run are the driver's. The agent's outcomes come
from its runs in closed-loop control.
"""

import json
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from digital_factory.v1.agent.autopilot import (
    FAILED_TURN_NOTE,
    FALLBACK_LIMIT,
    FALLBACK_STOP_REASON,
    turn_failure,
)
from digital_factory.v1.agent.control import (
    AgentEvent,
    FactoryAgent,
    autopilot_message_id,
    shadow_prompt,
)
from digital_factory.v1.decision_log import DecisionLog
from digital_factory.v1.evaluation.metrics import read_only
from digital_factory.v1.plant.interface import Action, ActionResult, MarketPoint, Plant, Snapshot
from digital_factory.v1.policies.base import Policy, rule_tick

SHADOW_PREFIX = "[Shadow mode: recorded, not applied] "
LARGEST = 5  # how many of the largest differences `compare` lists

DECISIONS_QUERY = (
    "SELECT tick, who, mode, snapshot, actions, note FROM decisions ORDER BY tick, rowid"
)


class ShadowPlant:
    """The plant as the agent sees it in shadow mode: its reads and actions go to a copy.

    The copy is made at the start of each tick: at the first read or action
    after the agent's turn ended or the real plant moved on. Each action acts
    on the copy and returns the copy's result, its message starting with
    SHADOW_PREFIX. `tick()` only marks the agent's turn as over: the real
    plant moves on when its driver ticks it.
    """

    applies_actions = False

    def __init__(self, real: Plant) -> None:
        self.real = real
        self.seed = real.seed
        self.config = real.config
        self.turns_over = 0  # the agent's turns that ended with `tick()`
        self._copy: Plant | None = None
        self._copy_tick = -1  # the real plant's tick when the copy was made

    @property
    def view(self) -> Plant:
        """The copy of the real plant that the agent reads and acts on in this tick."""
        tick = self.real.snapshot().tick
        if self._copy is None or tick != self._copy_tick:
            self._copy, self._copy_tick = self.real.clone(), tick
        return self._copy

    def snapshot(self) -> Snapshot:
        return self.view.snapshot()

    def forecast(self) -> dict[int, dict[str, MarketPoint]]:
        return self.view.forecast()

    def apply(self, action: Action) -> ActionResult:
        """Act on the copy, not on the real plant, and say so in the result's message."""
        result = self.view.apply(action)
        return ActionResult(result.ok, SHADOW_PREFIX + result.message)

    def tick(self) -> None:
        """Mark the agent's turn as over. The real plant stays where it is: its driver ticks it."""
        self.turns_over += 1
        self._copy = None

    def check_run(self, ticks: int) -> None:
        self.real.check_run(ticks)

    def clone(self) -> "ShadowPlant":
        """An independent copy: a shadow of a copy of the real plant, showing what this one does."""
        view = self.view
        other = ShadowPlant(self.real.clone())
        other._copy, other._copy_tick = view.clone(), self._copy_tick
        other.turns_over = self.turns_over
        return other

    def status_text(self) -> str:
        return self.view.status_text()

    def financials(self) -> dict[str, Any]:
        return self.view.financials()

    def rules_text(self) -> str:
        return self.real.rules_text()

    def log_issue(self, category: str, description: str) -> str:
        return self.view.log_issue(category, description)


# Given a tick's step (1 to the run's ticks) and the agent's events in it, why
# the agent must stop, or None.
StopRule = Callable[[int, list[AgentEvent]], str | None]


def run_shadow(
    agent: FactoryAgent,
    driver: Policy,
    ticks: int,
    decisions: DecisionLog | None = None,
    stop: StopRule | None = None,
) -> str | None:
    """Shadow mode for `ticks` ticks: `agent` decides on its ShadowPlant, `driver` runs the plant.

    `agent` controls a ShadowPlant (`agent.tools.plant`). Each tick the agent
    takes its turn, started by the shadow standing message; then the driver
    decides on the real plant, its actions are applied and recorded in
    `decisions`, and the real plant ticks. A turn that fails or is refused is
    recorded as it stands (its reads and actions, which reached only the
    copy), and the agent takes the next tick's turn, as in closed-loop
    control. The agent stops for good after FALLBACK_LIMIT such turns in a
    row, or once `stop` gives a reason (by default the autopilot's stop rule
    for a plant that can do nothing more; `stop` is given the tick's events
    without the failure, which is handled here). The driver runs every tick
    whatever the agent does, so the real plant's history is the driver's
    alone. Returns why the agent stopped, or None if it took every tick's turn.
    """
    shadow = agent.tools.plant
    if not isinstance(shadow, ShadowPlant):
        raise TypeError("Shadow mode needs an agent whose plant is a ShadowPlant.")
    session_id = str(uuid.uuid4())
    reason, failed_in_a_row = None, 0
    for step in range(1, ticks + 1):
        events = [] if reason else _shadow_turn(agent, step, ticks, session_id)
        rule_tick(shadow.real, driver, decisions)
        if reason is not None:
            continue
        failure = turn_failure(events)
        if failure is not None:
            # The clock didn't move for the agent: record the failed turn at its tick.
            agent.record_unfinished_turn(FAILED_TURN_NOTE + failure, session_id=session_id)
        failed_in_a_row = failed_in_a_row + 1 if failure is not None else 0
        reason = _stop_reason(agent, stop, step, _without_failure(events))
        if reason is None and failed_in_a_row >= FALLBACK_LIMIT:
            reason = FALLBACK_STOP_REASON
    return reason


def _without_failure(events: list[AgentEvent]) -> list[AgentEvent]:
    """A tick's events less its failure or refusal, which `run_shadow` handles itself."""
    return [event for event in events if event.kind not in ("error", "refusal")]


def _stop_reason(
    agent: FactoryAgent, stop: StopRule | None, step: int, events: list[AgentEvent]
) -> str | None:
    return stop(step, events) if stop else agent.autopilot_stop_reason(events)


def _shadow_turn(agent: FactoryAgent, step: int, ticks: int, session_id: str) -> list[AgentEvent]:
    """The agent's turn at tick `step` of `ticks` in shadow mode: its events."""
    prompt = shadow_prompt(step, ticks)
    return list(
        agent.stream_message(prompt, session_id=session_id, message_id=autopilot_message_id())
    )


# --- Comparing the agent's decisions with the driver's ------------------------------


@dataclass(frozen=True)
class TickComparison:
    """One tick of shadow mode: the units of each product each decider started."""

    tick: int
    agent: dict[str, int]  # product -> units the agent's accepted start_job actions start
    driver: dict[str, int]  # product -> units the driver's start_job actions started
    difference: int  # the absolute differences, added up over the products
    note: str  # the agent's note


@dataclass(frozen=True)
class Comparison:
    """The agent's decisions in shadow mode set against the driver's, over the ticks both decided.

    The units the agent wanted to start are those of its start_job actions the
    copy of the plant accepted, which the plant would have accepted too; the
    copy's refusals are counted in `refused`. Percentages run from 0 to 100; a
    figure with no tick to count is None.
    """

    agent: str | None  # agent:<model>
    driver: str | None  # rule:<name>
    ticks: int  # the ticks both decided (a failed turn of the agent's is no decision)
    same_pct: float | None  # % of those ticks where both started the same units of each product
    mean_abs_difference: float | None  # units, over ticks and products
    agent_actions: int  # the agent's actions, accepted or not
    refused: int  # the agent's actions the copy refused
    largest: tuple[TickComparison, ...]  # up to LARGEST ticks with the largest difference
    by_tick: tuple[TickComparison, ...]


def compare(db_path: str) -> Comparison:
    """Compare the agent's shadow decisions with the driver's, from a run's plant file.

    The agent's rows are those in mode `shadow`, the driver's those of a rule
    (`rule:<name>`). A failed turn's row (its note starts with FAILED_TURN_NOTE)
    is no decision, so its tick isn't compared; its actions still count in
    `agent_actions` and `refused`. The file is only read.
    """
    with read_only(db_path) as conn:
        rows = [_decoded(row) for row in conn.execute(DECISIONS_QUERY)]
    agent_rows = {row["tick"]: row for row in rows if row["mode"] == "shadow"}
    driver_rows = {row["tick"]: row for row in rows if row["who"].startswith("rule:")}
    decided = {tick for tick, row in agent_rows.items() if not _failed(row)}
    by_tick = tuple(
        _tick_comparison(agent_rows[tick], driver_rows[tick])
        for tick in sorted(decided & driver_rows.keys())
    )
    agent_actions = [action for row in agent_rows.values() for action in row["actions"]]
    pairs = sum(len(tick.agent) for tick in by_tick)
    return Comparison(
        agent=_only_who(agent_rows.values()),
        driver=_only_who(driver_rows.values()),
        ticks=len(by_tick),
        same_pct=_share(sum(tick.difference == 0 for tick in by_tick), len(by_tick), 100),
        mean_abs_difference=_share(sum(tick.difference for tick in by_tick), pairs),
        agent_actions=len(agent_actions),
        refused=sum(not action["ok"] for action in agent_actions),
        largest=_largest(by_tick),
        by_tick=by_tick,
    )


def _failed(row: Mapping[str, Any]) -> bool:
    """Whether a decision row records a failed turn rather than a decision."""
    return (row["note"] or "").startswith(FAILED_TURN_NOTE)


def _decoded(row: Sequence[Any]) -> dict[str, Any]:
    tick, who, mode, snapshot, actions, note = row
    return {
        "tick": tick,
        "who": who,
        "mode": mode,
        "snapshot": json.loads(snapshot),
        "actions": json.loads(actions),
        "note": note,
    }


def _tick_comparison(agent: Mapping[str, Any], driver: Mapping[str, Any]) -> TickComparison:
    wanted, started = _units_started(agent), _units_started(driver)
    return TickComparison(
        tick=agent["tick"],
        agent=wanted,
        driver=started,
        difference=sum(abs(wanted[product] - started[product]) for product in wanted),
        note=agent["note"],
    )


def _units_started(row: Mapping[str, Any]) -> dict[str, int]:
    """The units of each of the plant's products that a decision's accepted starts start."""
    products = list(row["snapshot"]["stock"])
    units = dict.fromkeys(products, 0)
    for action in row["actions"]:
        if action["kind"] == "start_job" and action["ok"]:
            # A plant with one product accepts a start that doesn't name it.
            units[action["args"].get("product", products[0])] += action["args"]["qty"]
    return units


def _largest(by_tick: Sequence[TickComparison]) -> tuple[TickComparison, ...]:
    """The ticks where the deciders differed, the largest difference first (then by tick)."""
    differing = [tick for tick in by_tick if tick.difference > 0]
    return tuple(sorted(differing, key=lambda tick: (-tick.difference, tick.tick))[:LARGEST])


def _only_who(rows: Iterable[Mapping[str, Any]]) -> str | None:
    """The decider of these rows, or None if there are none."""
    return next((row["who"] for row in rows), None)


def _share(part: float, whole: float, scale: float = 1) -> float | None:
    return part / whole * scale if whole > 0 else None
