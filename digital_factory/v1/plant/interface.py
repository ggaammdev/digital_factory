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

# ACTION_KINDS: the kinds of action a plant accepts (defined with the config,
# whose write-back limits name them), and their arguments:
#   start_job       order_id: str, qty: int, product: str, machine: str
#   cancel_job      order_id: str
#   repair_machine  machine: str
#   change_shift    shift: "DAY" or "NIGHT"
# A plant with one product may be sent no product, and one with one machine
# no machine; with several, an action that leaves one out is refused.
from digital_factory.v1.plant.config import ACTION_KINDS as ACTION_KINDS
from digital_factory.v1.plant.config import PlantConfig

# What the most recent tick sold of each product, and what each machine did.
PRODUCT_SALES = ("demand", "price", "units_sold", "revenue", "holding_cost", "units_finished")
MACHINE_WORK = ("units_finished", "repairs", "repair_cost", "changeovers")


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
    # It has broken down: its jobs are paused and it starts no job until it is
    # repaired. (A machine at 0 health is worn out, not broken: it starts no
    # job either, but its jobs carry on.)
    broken: bool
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
    # Sales and costs of the most recent tick; empty before it. Its figures are
    # the tick's totals. A plant with one product and one machine has no more;
    # any other also gives them per product under "products" and per machine
    # under "machines" (see `product_sales` and `machine_work`).
    last_tick: Mapping[str, Any]


def product_sales(snapshot: Snapshot) -> dict[str, dict[str, Any]]:
    """What the most recent tick sold of each product, by name: the keys of PRODUCT_SALES.

    Empty before the first tick. For a plant with one product and one
    machine they are the tick's own figures.
    """
    last = snapshot.last_tick
    if not last:
        return {}
    if "products" in last:
        return {name: dict(sales) for name, sales in last["products"].items()}
    (product,) = snapshot.stock
    return {product: {key: last[key] for key in PRODUCT_SALES}}


def machine_work(snapshot: Snapshot) -> dict[str, dict[str, Any]]:
    """What each machine did in the most recent tick, by name: the keys of MACHINE_WORK.

    Units finished on it, and the repairs and changeovers since the tick
    before. Empty before the first tick. For a plant with one product and one
    machine they are the tick's own figures, with no changeover (a machine
    that makes one product never changes over).
    """
    last = snapshot.last_tick
    if not last:
        return {}
    if "machines" in last:
        return {name: dict(work) for name, work in last["machines"].items()}
    (machine,) = snapshot.machines
    work = {key: last[key] for key in ("units_finished", "repairs", "repair_cost")}
    return {machine.name: {**work, "changeovers": 0}}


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

    def clone(self) -> "Plant":
        """An independent copy of the plant as it is now, that writes no history.

        Actions on the copy and its ticks leave this plant as it was. Shadow
        mode lets the agent act on such a copy.
        """
        ...

    def status_text(self) -> str:
        """The one-line status Claude and the command line read."""
        ...

    def financials(self) -> dict[str, Any]:
        """The cash balance and the plant's cost structure."""
        ...

    def rules_text(self) -> str:
        """How the plant works, in words, with its own numbers: for the system instruction."""
        ...

    def log_issue(self, category: str, description: str) -> str:
        """Record a request the control logic can't carry out."""
        ...
