"""The plant as the control logic sees it.

The agent, the benchmark rules and the UI reach a plant only through `Plant`:
they read its state as a `Snapshot`, ask it for a forecast, and send it
`Action`s, which it performs or refuses. Any plant that offers this interface
can be controlled the same way: today the emulated plant, later a real plant's
data feed.

The shapes allow several machines and products; the simple plant has one of
each.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from digital_factory.plant.config import PlantConfig

# The kinds of action a plant accepts, and their arguments:
#   start_job       order_id: str, qty: int
#   cancel_job      order_id: str
#   repair_machine  (none)
#   change_shift    shift: "DAY" or "NIGHT"
ACTION_KINDS = ("start_job", "cancel_job", "repair_machine", "change_shift")


@dataclass(frozen=True)
class Action:
    """A control signal sent to the plant on the write-back path."""

    kind: str
    args: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionResult:
    """What became of an action."""

    ok: bool  # False when the plant refused the action
    message: str  # what the plant says about it: what Claude reads


@dataclass(frozen=True)
class MarketPoint:
    """Demand (units buyers will take) and unit price for one product at one tick."""

    demand: int
    price: float


@dataclass(frozen=True)
class MachineView:
    name: str
    health: float  # % (0 to 100)
    in_production: int  # units in production on it now
    capacity: int  # units it can have in production at once
    broken: bool  # it can't start a job until it is repaired
    current_product: str | None  # the product of the last job started on it, if any


@dataclass(frozen=True)
class JobView:
    id: str
    product: str
    machine: str
    qty: int
    ticks_left: int
    cost: float  # what the job cost when it started


@dataclass(frozen=True)
class Snapshot:
    """The plant's state at one moment."""

    tick: int
    shift: str  # "DAY" or "NIGHT"
    cash: float
    stock: Mapping[str, int]  # product -> finished units not yet sold
    machines: tuple[MachineView, ...]
    jobs: tuple[JobView, ...]
    last_tick: Mapping[str, Any]  # sales and costs of the most recent tick; empty before it


class Plant(Protocol):
    """A plant the control logic can observe and act on."""

    seed: int  # fixes everything random about the plant
    config: PlantConfig
    applies_actions: bool  # whether `apply` changes the plant

    def snapshot(self) -> Snapshot:
        """The plant's current state."""
        ...

    def forecast(self) -> dict[int, dict[str, MarketPoint]]:
        """The market forecast for the coming ticks: tick -> product -> point."""
        ...

    def apply(self, action: Action) -> ActionResult:
        """Perform an action, or refuse it and say why."""
        ...

    def tick(self) -> None:
        """Move the plant on by one tick."""
        ...

    def check_run(self, ticks: int) -> None:
        """Raise ValueError, saying why, if the plant can't run `ticks` more ticks.

        A plant whose demand is replayed from a file ends where the file does.
        """
        ...

    def status_text(self) -> str:
        """The one-line status Claude and the command line read."""
        ...

    def financials(self) -> dict[str, float]:
        """The cash balance and the plant's cost structure."""
        ...

    def rules_text(self) -> str:
        """How the plant works, in words, with its own numbers: for the system instruction."""
        ...

    def log_issue(self, category: str, description: str) -> str:
        """Record a request the control logic can't carry out."""
        ...
