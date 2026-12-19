"""What a benchmark policy is: a rule that turns what it sees into a decision.

A policy decides from a snapshot of the plant, the market forecast and the
plant's config, and nothing else. It has no access to the plant, draws no
random numbers and does no input or output, so the same arguments always give
the same decision. That is what lets one rule serve as a benchmark, as the
driver of the plant in shadow mode and as the fallback.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from digital_factory.plant.config import PlantConfig
from digital_factory.plant.interface import Action, MarketPoint, Snapshot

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
