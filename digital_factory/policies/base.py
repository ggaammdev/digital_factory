"""What a planner is: a replaceable part that turns the plant's state into a schedule.

A planner plans from a snapshot of the plant, the forecast, its settings and
the plant's config, and nothing else. It has no access to the plant, draws no
random numbers and does no input or output, so the same arguments always give
the same plan. That is what lets one planner run the plant alone as a
benchmark, propose the schedule Claude reviews, and drive the plant in
shadow mode. The RL planner (`policies/rl.py`), whose policy is trained
beforehand, is one more behind the same interface.

`planner_tick` is one tick of a planner's part: it plans, applies the plan and
records it. The control loop (`policies/loop.py`) does the same with
`plan_and_apply` and `planner_row`, because it may plan a tick more than once.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Protocol

from digital_factory.decision_log import DecisionLog, DecisionRecord, action_entry
from digital_factory.plant.config import PlantConfig
from digital_factory.plant.interface import Action, Plant, Snapshot
from digital_factory.plant.summary import summarize
from digital_factory.policies.locks import Lock

# The forecast as `Plant.forecast()` gives it: tick -> family -> expected units ordered.
Forecast = Mapping[int, Mapping[str, float]]


@dataclass(frozen=True)
class Plan:
    """What a planner decided for one tick: the actions to send, in order, and a note."""

    actions: tuple[Action, ...]
    note: str  # what was queued and repaired, in a sentence; stored in the decision log


@dataclass(frozen=True)
class PlannerSettings:
    """The settings a planner plans with: a person sets them, and Claude may change the stock
    cover, for a person or in its review.

    `stock_cover` maps each stock family to the ticks of expected demand the
    planner keeps in stock for each of its SKUs. `locks` are the jobs a person
    has placed, which every planner schedules the rest around
    (`policies/locks.py`); whoever drives the plant keeps them up to date.
    """

    stock_cover: Mapping[str, int]
    locks: tuple[Lock, ...] = ()

    @classmethod
    def default(cls, config: PlantConfig) -> "PlannerSettings":
        """The settings the config gives: each stock family's `stock_cover`, and no locks."""
        return cls(
            {
                family.name: family.stock_cover or 0
                for family in config.families
                if family.kind == "stock"
            }
        )


@dataclass(frozen=True)
class PlannedTick:
    """What a planner did at one tick, over all the times it planned it."""

    seen: Snapshot  # the state when it first planned the tick, before any of its actions
    forecast: Forecast  # the forecast then
    plan: Plan  # every action it sent, in order, and a note on all of them
    entries: tuple[dict[str, Any], ...]  # each action with the plant's answer, for its row


class Planner(Protocol):
    """A planner, known by its `name`, that schedules the plant one tick at a time."""

    name: str

    def plan(
        self,
        snapshot: Snapshot,
        forecast: Forecast,
        settings: PlannerSettings,
        config: PlantConfig,
    ) -> Plan:
        """The planner's plan for the tick of `snapshot`."""
        ...

    def explain(
        self,
        snapshot: Snapshot,
        forecast: Forecast,
        settings: PlannerSettings,
        config: PlantConfig,
        job: str,
    ) -> str:
        """Why `job`, by its id, is where `snapshot` shows it, in a few plain sentences.
        `snapshot` is the plant's state with the planner's plan for the tick carried out."""
        ...


def standing(snapshot: Snapshot, settings: PlannerSettings, job: str) -> str | None:
    """What every planner says of a job that its rule didn't put where it is: it isn't there, a
    person locked or holds it, or it is running. None for any other job."""
    view = next((view for view in snapshot.jobs if view.id == job), None)
    if view is None:
        return f"No job {job!r} is queued, held or running."
    held = f"{view.machine} skips it until it is released"
    if any(lock.job == job for lock in settings.locks):
        now = {"held": f" It is held too: {held}.", "running": " It is being made now."}
        return (
            f"A person locked {job} on {view.machine}: the planner leaves it there and plans the "
            f"other jobs around it.{now.get(view.state, '')}"
        )
    if view.state == "held":
        return f"A person holds {job}: {held}, and the planner leaves it alone."
    if view.state == "running":
        return f"{job} is being made on {view.machine}, and a running job is never moved."
    return None


def planner_tick(
    plant: Plant,
    planner: Planner,
    settings: PlannerSettings,
    decisions: DecisionLog | None = None,
    mode: str = "planner",
) -> Plan:
    """The planner's part of one tick: plan, and apply the plan. It doesn't tick the plant.

    Takes a snapshot and the forecast, asks the planner for its plan, sends
    the plan's actions to the plant in order, and records the planner's row in
    `decisions` if given: `who` = "planner:<name>", in `mode`, the summary of
    the state it saw, each action with the plant's answer, the settings and
    the note. Returns the plan.
    """
    planned = plan_and_apply(plant, planner, settings)
    if decisions is not None:
        decisions.record(planner_row(planned, planner, settings, plant.config, mode))
    return planned.plan


def plan_and_apply(
    plant: Plant,
    planner: Planner,
    settings: PlannerSettings,
    earlier: PlannedTick | None = None,
) -> PlannedTick:
    """Plan the plant's tick as it is now, and send the plan's actions to the plant in order.

    `earlier` is what the planner did at this tick before, if it planned it
    already: the result then covers both.
    """
    snapshot, forecast = plant.snapshot(), plant.forecast()
    plan = planner.plan(snapshot, forecast, settings, plant.config)
    entries = tuple(
        action_entry(action, plant.apply(action), plant.applies_actions) for action in plan.actions
    )
    if earlier is None:
        return PlannedTick(snapshot, forecast, plan, entries)
    return replace(
        earlier, plan=_together(earlier.plan, plan), entries=(*earlier.entries, *entries)
    )


def planner_row(
    planned: PlannedTick,
    planner: Planner,
    settings: PlannerSettings,
    config: PlantConfig,
    mode: str = "planner",
) -> DecisionRecord:
    """The planner's row of the decision log for a tick; `settings` are those it planned with
    last."""
    return DecisionRecord(
        who=f"planner:{planner.name}",
        mode=mode,
        tick=planned.seen.tick,
        state=summarize(planned.seen, planned.forecast, config),
        actions=planned.entries,
        settings=settings,
        note=planned.plan.note,
    )


def _together(first: Plan, second: Plan) -> Plan:
    """Two plans of one tick as one, the second made after a change: all their actions, and a
    note on both. A plan without actions adds nothing to say."""
    if not first.actions:
        return second
    if not second.actions:
        return first
    return Plan(first.actions + second.actions, f"{first.note} After a change: {second.note}")
