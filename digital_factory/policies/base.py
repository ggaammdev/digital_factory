"""What a planner is: a replaceable part that turns the plant's state into a schedule.

A planner plans from a snapshot of the plant, the forecast, its settings and
the plant's config, and nothing else. It has no access to the plant, draws no
random numbers and does no input or output, so the same arguments always give
the same plan. That is what lets one planner run the plant alone as a
benchmark, propose the schedule Claude reviews, and drive the plant in
shadow mode. A learning planner could take its place behind the same
interface.

`planner_tick` is one tick of a planner's part: it plans and applies the plan.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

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
    """The settings a planner plans with: a person sets them, and Claude's review may change the
    stock cover.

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
    snapshot = plant.snapshot()
    forecast = plant.forecast()
    plan = planner.plan(snapshot, forecast, settings, plant.config)
    actions = [
        action_entry(action, plant.apply(action), plant.applies_actions) for action in plan.actions
    ]
    if decisions is not None:
        record = DecisionRecord(
            who=f"planner:{planner.name}",
            mode=mode,
            tick=snapshot.tick,
            state=summarize(snapshot, forecast, plant.config),
            actions=actions,
            settings=settings,
            note=plan.note,
        )
        decisions.record(record)
    return plan
