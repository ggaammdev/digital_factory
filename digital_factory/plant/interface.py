"""The plant as the control logic sees it.

The planners, Claude's review and the UI reach a plant only through `Plant`:
they read its state as a `Snapshot`, ask it for a forecast of the units each
product family will be ordered, and send it `Action`s, which it performs or
refuses with a message saying why. Any plant that offers this interface can
be controlled the same way: today the emulated plant, later a real plant's
data feed.

Ticks are about an hour. Each open order and each job carries the tick it is
expected to finish in: the tick in whose work its last units are made, if
nothing broke and cash sufficed (a broken machine counts as repaired now).
An order is at risk when that tick is after its due tick, and late when its
due tick has passed.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

# ACTION_KINDS: the kinds of action a plant accepts (defined with the config,
# whose write-back limits name Claude's changes), and their arguments:
#   queue_job       machine: str, sku: str, qty: int, orders: list of order ids
#                   (empty for a job for stock), position: int (optional; the
#                   end by default). qty covers the orders' units at least.
#   cancel_job      job: str (queued or held; its orders become unassigned)
#   move_job        job: str, machine: str (of the job's group), position: int
#   hold_job        job: str (queued; the machine skips it until released)
#   release_job     job: str (held)
#   repair_machine  machine: str
# A position counts the jobs waiting in a machine's queue, after the running
# one: 0 is next to start. A position past the end means the end.
from digital_factory.plant.config import ACTION_KINDS as ACTION_KINDS
from digital_factory.plant.config import PlantConfig

JOB_STATES = ("queued", "held", "running")


@dataclass(frozen=True)
class Action:
    """A control signal sent to the plant on the write-back path."""

    kind: str  # one of ACTION_KINDS
    args: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionResult:
    """What became of an action."""

    ok: bool  # False when the plant refused the action
    message: str  # what the plant says about it: what Claude reads


@dataclass(frozen=True)
class OrderView:
    """An open order: placed, not yet shipped."""

    id: str
    sku: str
    family: str
    kind: str  # its family's kind: "stock" or "order"
    qty: int
    placed_at: int
    due_at: int
    price: float  # $ per unit, the rush premium included
    rush: bool
    job: str | None  # the job it is assigned to, if any
    expected_finish: int | None  # its job's; None when unassigned or its job is held


@dataclass(frozen=True)
class JobView:
    """A job in a machine's queue: queued, held, or running."""

    id: str
    machine: str
    sku: str
    family: str
    qty: int
    orders: tuple[str, ...]  # the open orders it is made for; none for a job for stock
    state: str  # one of JOB_STATES
    due_at: int | None  # the earliest due tick of its orders; None for a job for stock
    expected_finish: int | None  # None for a held job


@dataclass(frozen=True)
class MachineView:
    name: str
    group: str
    rate: int  # units made per tick
    health: float  # 0 to 100
    broken: bool  # broken down: its job is paused and it starts none until repaired
    last_family: str | None  # the family of the last job it started, if any
    queue: tuple[str, ...]  # job ids in order, the running one first


@dataclass(frozen=True)
class Snapshot:
    """The plant's state at one moment."""

    tick: int
    cash: float
    stock: Mapping[str, int]  # sku -> units; only SKUs that have stock
    orders: tuple[OrderView, ...]  # open orders, in the order they arrived
    jobs: tuple[JobView, ...]  # queued, held and running, machine by machine in queue order
    machines: tuple[MachineView, ...]
    last_tick: Mapping[str, Any]  # the most recent tick's totals; empty before the first tick


class Plant(Protocol):
    """A plant the control logic can observe and act on."""

    seed: int  # fixes everything random about the plant
    config: PlantConfig
    applies_actions: bool  # whether `apply` changes the plant; False in shadow mode

    def snapshot(self) -> Snapshot:
        """The plant's current state."""
        ...

    def forecast(self) -> dict[int, dict[str, float]]:
        """The forecast for the coming ticks: tick -> family -> expected units ordered."""
        ...

    def apply(self, action: Action) -> ActionResult:
        """Perform an action, or refuse it and say why."""
        ...

    def tick(self) -> None:
        """Move the plant on by one tick: machines work, orders ship, costs are paid, and
        the next tick's orders arrive."""
        ...

    def check_run(self, ticks: int) -> None:
        """Raise ValueError, saying why, if the plant can't run `ticks` more ticks.

        A plant whose orders are replayed from a file ends where the file does.
        """
        ...

    def stalled_reason(self) -> str | None:
        """Why the plant can't go on, in words, or None while it can."""
        ...

    def clone(self) -> "Plant":
        """An independent copy of the plant as it is now, that writes no history.

        Actions on the copy and its ticks leave this plant as it was. Shadow
        mode lets Claude act on such a copy.
        """
        ...

    def rules_text(self) -> str:
        """How the plant works, in words, with its own numbers: for the system instruction."""
        ...

    def log_issue(self, category: str, description: str) -> str:
        """Record a request the control logic can't carry out."""
        ...
