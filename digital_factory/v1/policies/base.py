"""What a benchmark policy is: a rule that turns what it sees into a decision.

A policy decides from a snapshot of the plant, the market forecast and the
plant's config, and nothing else. It has no access to the plant, draws no
random numbers and does no input or output, so the same arguments always give
the same decision. That is what lets one rule serve as a benchmark, as the
driver of the plant in shadow mode and as the fallback.

`rule_tick` is one tick of a rule running a plant, in each of those roles.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from digital_factory.v1.decision_log import DecisionLog, DecisionRecord, action_entry
from digital_factory.v1.plant.config import PlantConfig
from digital_factory.v1.plant.interface import Action, MarketPoint, Plant, Snapshot

# The market forecast as `Plant.forecast()` gives it: tick -> product -> point.
Forecast = Mapping[int, Mapping[str, MarketPoint]]


@dataclass(frozen=True)
class Decision:
    """What a rule decided for one tick: the actions to send, in order, and why."""

    actions: tuple[Action, ...]
    note: str  # stored in the decision log


class Policy(Protocol):
    """A benchmark rule, known by its `name`, that decides one tick at a time."""

    name: str

    def decide(self, snapshot: Snapshot, forecast: Forecast, config: PlantConfig) -> Decision:
        """The rule's decision for the tick of `snapshot`."""
        ...


def rule_tick(
    plant: Plant,
    policy: Policy,
    decisions: DecisionLog | None = None,
    mode: str = "closed-loop",
) -> Decision:
    """One tick of `policy` running `plant`.

    Takes a snapshot and the forecast, asks the rule for its decision, applies
    its actions in order, records the decision in `decisions` if given
    (`who` = "rule:<name>", in `mode`, no prompt, each action with the plant's
    answer), then ticks the plant. Returns the rule's decision.

    `mode` is closed-loop for a rule that runs the plant, as a benchmark or as
    the driver in shadow mode, and fallback for a rule that runs a tick the
    agent failed.
    """
    snapshot = plant.snapshot()
    forecast = plant.forecast()
    decision = policy.decide(snapshot, forecast, plant.config)
    actions = [
        action_entry(action, plant.apply(action), plant.applies_actions)
        for action in decision.actions
    ]
    if decisions is not None:
        record = DecisionRecord(
            who=f"rule:{policy.name}",
            mode=mode,
            snapshot=snapshot,
            note=decision.note,
            forecast=forecast,
            actions=actions,
        )
        decisions.record(record)
    plant.tick()
    return decision
