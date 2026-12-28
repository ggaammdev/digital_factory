"""Shadow mode: Claude reviews every tick beside a planner that runs the plant alone.

Before Claude's changes reach a plant, its review runs in shadow mode: the
plant goes on under its existing control logic, and what Claude would change
is recorded and never applied. Here a planner stands in for that logic.

- `ShadowPlant` is the plant as Claude sees it: a copy of the real one, on
  which it reads and acts. The answers to its changes say so.
- `run_shadow` runs the two together. Each tick the planner plans the real
  plant, Claude reviews that schedule on a new copy, and the real plant
  ticks. The planner leaves its row in the decision log and Claude its own,
  in mode `shadow`, with no action applied.
- `compare` reads such a run's decision log and gives how often, how much and
  in which ways Claude would have changed the planner's schedule. It counts
  the changes Claude made in closed-loop control the same way.

What Claude's changes would have brought isn't measured: the metrics of a
shadow run are the planner's. The outcome of its review comes from its runs
in closed-loop control.
"""

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from digital_factory.agent.autopilot import (
    ClosedLoop,
    closed_loop_stop_reason,
    closed_loop_tick,
)
from digital_factory.agent.control import FactoryAgent
from digital_factory.agent.conversation import FAILED_TURN_NOTE
from digital_factory.agent.tools import SHADOW_PREFIX
from digital_factory.decision_log import DecisionLog
from digital_factory.evaluation.metrics import read_only
from digital_factory.plant.config import CHANGE_KINDS
from digital_factory.plant.interface import Action, ActionResult, Plant, Snapshot
from digital_factory.policies.base import Plan, Planner, PlannerSettings, planner_tick

MOST_CHANGED = 5  # how many of the ticks with the most changes `compare` lists

# Claude's rows: a run's file has them in one mode, shadow or closed-loop.
REVIEWS_QUERY = "SELECT tick, actions, note FROM decisions WHERE who LIKE 'agent:%' ORDER BY tick"


class ShadowPlant:
    """The plant as Claude sees it in shadow mode: its reads and changes go to a copy of `real`.

    The copy is made when this is built, and again by `renew`: call that each
    tick once the planner's part of it is done, so that Claude reviews the
    planner's schedule, without its own changes of earlier ticks. Whoever
    runs `real` ticks it; `tick` here does nothing.
    """

    applies_actions = False

    def __init__(self, real: Plant) -> None:
        self.real = real
        self.seed = real.seed
        self.config = real.config
        self._copy = real.clone()

    def renew(self) -> None:
        """Make a new copy, of the real plant as it is now."""
        self._copy = self.real.clone()

    def snapshot(self) -> Snapshot:
        return self._copy.snapshot()

    def forecast(self) -> dict[int, dict[str, float]]:
        return self._copy.forecast()

    def apply(self, action: Action) -> ActionResult:
        """Act on the copy, not on the real plant, and say so in the result's message."""
        result = self._copy.apply(action)
        return ActionResult(result.ok, SHADOW_PREFIX + result.message)

    def tick(self) -> None:
        """Nothing: the end of Claude's turn moves neither the real plant nor the copy."""

    def check_run(self, ticks: int) -> None:
        self.real.check_run(ticks)

    def stalled_reason(self) -> str | None:
        """Why the real plant can't go on: what Claude did to the copy doesn't count."""
        return self.real.stalled_reason()

    def clone(self) -> "ShadowPlant":
        """An independent copy: a shadow of a copy of the real plant, showing what this one does."""
        other = ShadowPlant(self.real.clone())
        other._copy = self._copy.clone()
        return other

    def rules_text(self) -> str:
        return self.real.rules_text()

    def log_issue(self, category: str, description: str) -> str:
        return self.real.log_issue(category, description)


# Given the run's loop after a tick, why Claude must stop there, or None.
StopRule = Callable[[ClosedLoop], str | None]


@dataclass(frozen=True)
class ShadowRun:
    """How a shadow run went for Claude; the planner ran every tick."""

    loop: ClosedLoop  # its counts: `reviewed_ticks` and `failed_turns`
    stop_reason: str | None  # why Claude stopped, or None if it took a turn at every tick


def run_shadow(
    agent: FactoryAgent,
    planner: Planner,
    settings: PlannerSettings,
    ticks: int,
    decisions: DecisionLog | None = None,
    stop: StopRule | None = None,
) -> ShadowRun:
    """Shadow mode for `ticks` ticks: `planner` runs the real plant, and `agent` reviews.

    `agent` is built on a `ShadowPlant`, with `planner=None` and `settings`.
    Each tick the planner plans the real plant with `settings`, never with a
    stock cover Claude changed, its row recorded in `decisions`; Claude
    reviews the plan on a new copy, in a new conversation with its last
    notes, as in closed-loop control (`closed_loop_tick`); and the real plant
    ticks.

    A turn that fails or is refused is recorded, and Claude goes on at the
    next tick. It stops for good for closed-loop control's reasons
    (`closed_loop_stop_reason`: FAILURE_LIMIT failed turns in a row, or a
    real plant that can't go on), or once `stop` gives one, which is asked
    after each of Claude's ticks but the last. The planner runs every tick
    whatever Claude does, so the real plant's history is the planner's alone.

    Raises ValueError before the first tick if the plant can't run that long.
    An exception of the planner or the real plant is raised.
    """
    shadow = _shadow_plant(agent, settings)
    shadow.check_run(ticks)
    loop, reason = ClosedLoop(), None
    for step in range(1, ticks + 1):
        plan = planner_tick(shadow.real, planner, settings, decisions)
        if reason is None:
            shadow.renew()
            _review(agent, loop, plan, step, ticks)
        shadow.real.tick()
        if reason is None:
            reason = _stop_reason(agent, loop, stop if step < ticks else None)
    return ShadowRun(loop, reason)


def _shadow_plant(agent: FactoryAgent, settings: PlannerSettings) -> ShadowPlant:
    """The agent's plant, once it is sure that the agent only shadows, with the right settings."""
    shadow = agent.tools.plant
    if not isinstance(shadow, ShadowPlant):
        raise TypeError("Shadow mode needs an agent whose plant is a ShadowPlant.")
    if agent.tools.settings != settings:
        raise ValueError("Shadow mode needs an agent built with the settings the planner uses.")
    return shadow


def _review(agent: FactoryAgent, loop: ClosedLoop, plan: Plan, step: int, ticks: int) -> None:
    """Claude's turn at tick `step` of `ticks`, on the schedule `plan` left."""
    agent.begin_tick(plan)
    for _ in closed_loop_tick(agent, loop, step, ticks):
        pass  # the turn runs as its events are read


def _stop_reason(agent: FactoryAgent, loop: ClosedLoop, stop: StopRule | None) -> str | None:
    reason = closed_loop_stop_reason(agent, loop)
    return stop(loop) if reason is None and stop is not None else reason


# --- How Claude changed the planner's schedule, or would have ---


@dataclass(frozen=True)
class TickChanges:
    """One tick Claude reviewed."""

    tick: int
    changes: int  # its accepted changes
    note: str  # Claude's note


@dataclass(frozen=True)
class Comparison:
    """How Claude changed the planner's schedule over the ticks it reviewed, or in shadow mode
    how it would have.

    A change counts when it was accepted: in shadow mode, by the copy of the
    plant Claude acts on. The refused ones are counted apart, in `refused`: a tick
    with nothing but refused changes is one where Claude changed nothing. A
    turn that failed is no decision, so its tick is left out of every figure,
    with the changes it made before it failed. In closed-loop control those
    reached the plant, and `Metrics.claude_changes` counts them.
    """

    ticks: int  # the ticks compared: those of the turns Claude completed
    unchanged_pct: float | None  # % of them where it changed nothing; None with no tick
    changes: dict[str, int]  # its changes by kind, every kind listed
    mean_changes: float | None  # its changes a tick, on average; None with no tick
    refused: int
    most_changed: list[TickChanges]  # up to MOST_CHANGED ticks with changes, the most first

    def as_dict(self) -> dict[str, Any]:
        """The comparison as plain JSON values."""
        return asdict(self)


def compare(db_path: str) -> Comparison:
    """Compare Claude's review with the planner's schedule, from the plant file of a run in
    shadow mode or in closed-loop control.

    Reads Claude's rows of the decision log; one whose note starts with
    FAILED_TURN_NOTE is a failed turn's. The file is only read.
    """
    with read_only(db_path) as conn:
        rows = conn.execute(REVIEWS_QUERY).fetchall()
    kinds: Counter[str] = Counter()
    reviewed: list[TickChanges] = []
    refused = 0
    for tick, stored, note in rows:
        if note.startswith(FAILED_TURN_NOTE):
            continue
        actions = json.loads(stored)
        accepted = [action["kind"] for action in actions if action["ok"]]
        kinds.update(accepted)
        refused += len(actions) - len(accepted)
        reviewed.append(TickChanges(tick, len(accepted), note))
    changed = [tick for tick in reviewed if tick.changes]
    ticks = len(reviewed)
    return Comparison(
        ticks=ticks,
        unchanged_pct=(ticks - len(changed)) / ticks * 100 if ticks else None,
        changes={kind: kinds[kind] for kind in CHANGE_KINDS},
        mean_changes=kinds.total() / ticks if ticks else None,
        refused=refused,
        # Of ticks with as many changes, the earlier first: the sort keeps their order.
        most_changed=sorted(changed, key=lambda tick: -tick.changes)[:MOST_CHANGED],
    )
