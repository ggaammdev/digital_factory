"""The emulated plant: customer orders made on machines, shipped or stocked, and the cash.

It stands in for a factory so that the control logic has a plant to observe
and act on; no real plant feeds it data or receives its decisions. Time moves
in ticks of about an hour, and work follows the orders.

Orders come from the source the config's `[orders]` table names
(`plant/orders.py`). The plant starts at tick 0 with tick 0's orders. An order
of a `stock` family is filled from its SKU's stock as far as the stock goes,
and the rest of its units are lost. An order of an `order` family ships at
once when its SKU's stock covers all of it; otherwise it stays open until a
job makes it.

A job makes one SKU on one machine, for some open orders of that SKU or for
stock. Each machine has a queue of jobs. A planner queues and cancels jobs, and
some move them; Claude moves, holds and releases them, for a person or in its
review; both may repair a machine.
Each is an `Action` (`plant/interface.py`), performed or refused with a
message saying why.

One tick, `tick()`, in this order:

1. Each machine that isn't broken may break down, the likelier the lower its
   health below its `below_health`. A broken machine makes nothing: its
   running job keeps its progress and pauses, and it starts no job until a
   repair.
2. Each machine that works, in config order, has `rate` units of capacity,
   spent in queue order on one job at a time: on its running job, and when
   that finishes, on the next job that isn't held, whose materials
   (`qty × unit_cost`) it pays as it starts it; when cash is short, the
   machine idles for the rest of the tick. A job of another family than the
   machine's last one first takes `changeover_ticks × rate` units of
   capacity to change over, which may end mid-tick or span ticks. Each unit
   made wears the machine by `wear_per_unit` health points.
3. A finished job's units go to its orders, earliest due first; each order
   ships and pays `qty × price`, less `late_penalty` of that for every tick it
   is late (never below zero). Units its orders don't need go to stock.
4. An open order `cancel_after` ticks past due is cancelled and pays nothing.
   It leaves its job, whose units go to the job's other orders, then stock.
5. The running cost and the holding cost of every unit in stock are paid.
6. The clock moves on, and the new tick's orders arrive.

The totals of the tick (`last_tick`) count what happened at its clock: the
orders that arrived at it and what they shipped from stock, the repairs made
in it, the tick's work, and its costs. `last_machines` holds what each
machine did in it, and `last_families` each product family's figures.

Given a `History` (`plant/history.py`), the plant writes it at the end of
each tick: the tick's totals, a row per family and machine, and the orders
and jobs new or changed since the last write that succeeded, so a failed
write doesn't lose them. A failed write doesn't stop the plant. A plant
without a history writes nothing.

Its seed fixes everything random about it: the same seed gives the same
orders, forecasts and breakdowns. Given no seed, it takes one from
`os.urandom` and keeps it in `seed`.
"""

import copy
import logging
import math
import os
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from digital_factory.plant.config import (
    ACTION_KINDS,
    FamilyConfig,
    MachineConfig,
    PlantConfig,
    dollars,
    names,
    plural,
)
from digital_factory.plant.history import History, TickLog
from digital_factory.plant.interface import (
    Action,
    ActionResult,
    JobView,
    MachineView,
    OrderView,
    Snapshot,
)
from digital_factory.plant.orders import Order, OrderError, OrderSource, source
from digital_factory.plant.rules_text import rules_text

_logger = logging.getLogger(__name__)

# Each action's arguments: those it needs, then those it may leave out.
_ARGUMENTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "queue_job": (("machine", "sku", "qty", "orders"), ("position",)),
    "cancel_job": (("job",), ()),
    "move_job": (("job", "machine", "position"), ()),
    "hold_job": (("job",), ()),
    "release_job": (("job",), ()),
    "repair_machine": (("machine",), ()),
}
# The money in the tick totals, rounded to the cent.
_MONEY = (
    "cash",
    "revenue",
    "penalties",
    "materials_cost",
    "running_cost",
    "holding_cost",
    "repair_cost",
)
# An order's figures in the history until it ships, is lost or is cancelled.
_NOT_SHIPPED = {
    "job": None,
    "shipped_at": None,
    "cancelled_at": None,
    "units_filled": 0,
    "units_lost": 0,
    "revenue": 0.0,
    "penalty": 0.0,
}


class _Refused(Exception):
    """An action the plant refuses: the message says why."""


@dataclass
class _Job:
    """A job in a machine's queue. Its orders are open and assigned to it."""

    id: str
    machine: str
    sku: str
    family: str
    qty: int
    orders: list[str]  # ids of the open orders it is made for; empty for a job for stock
    queued_at: int  # the tick it was queued at
    held: bool = False
    running: bool = False
    made: int = 0  # units made so far
    changeover_left: int = 0  # units of capacity its machine still spends changing over
    started_at: int | None = None
    materials_cost: float = 0.0  # paid when it starts

    @property
    def state(self) -> str:
        return "running" if self.running else "held" if self.held else "queued"


@dataclass
class _Machine:
    config: MachineConfig
    queue: list[_Job] = field(default_factory=list)  # the running job first
    health: float = 100.0
    broken: bool = False
    last_family: str | None = None  # the family of the last job it started

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def running(self) -> _Job | None:
        """Its running job, if any: always the first of its queue."""
        return self.queue[0] if self.queue and self.queue[0].running else None

    def insert(self, job: _Job, position: int | None) -> int:
        """Put a job in the queue at a position among the jobs waiting (0 is next to start,
        None or past the end is the end); returns the position it took."""
        ahead = 1 if self.running else 0
        waiting = len(self.queue) - ahead
        position = waiting if position is None else min(position, waiting)
        self.queue.insert(ahead + position, job)
        return position

    def changeover(self, family: str, after: str | None) -> int:
        """The units of capacity a job of `family` spends changing over after a job of `after`
        (None: no job yet, so none)."""
        if after is None or after == family:
            return 0
        return self.config.changeover_ticks * self.config.rate


@dataclass
class _Totals:
    """What happened at one tick of the clock: its orders, repairs, work and costs.

    `revenue` is the full price of what shipped; `penalties` is what late
    shipping took off it, so the cash moves by `revenue − penalties` less the
    costs.
    """

    tick: int
    cash: float = 0.0  # at the end of the tick, after its costs
    revenue: float = 0.0
    penalties: float = 0.0
    materials_cost: float = 0.0
    running_cost: float = 0.0
    holding_cost: float = 0.0
    repair_cost: float = 0.0
    repairs: int = 0
    breakdowns: int = 0
    orders_placed: int = 0
    orders_shipped: int = 0  # in full, or a stock order in part
    orders_shipped_late: int = 0
    orders_cancelled: int = 0
    units_made: int = 0
    units_shipped: int = 0
    units_lost: int = 0  # units of stock orders that stock couldn't fill
    units_in_stock: int = 0  # at the end of the tick
    jobs_started: int = 0
    jobs_finished: int = 0
    jobs_queued: int = 0  # queued and held, at the end of the tick

    def report(self) -> dict[str, Any]:
        """The totals as `last_tick` holds them, money to the cent."""
        totals = asdict(self)
        return {key: round(value, 2) if key in _MONEY else value for key, value in totals.items()}


@dataclass
class _MachineTick:
    """What one machine did at one tick of the clock: its repairs, breakdown and work."""

    units_made: int = 0
    changeover_units: int = 0  # capacity spent changing over, in units
    broken: bool = False  # broken through the tick's work, so it made nothing
    broke_down: bool = False  # it broke down at the start of the tick's work
    repairs: int = 0
    repair_cost: float = 0.0
    health: float = 100.0  # at the end of the tick

    def report(self) -> dict[str, Any]:
        """The figures as `last_machines` holds them: `busy` when it made units, and
        `changing_over` when it spent capacity changing over."""
        figures = asdict(self)
        figures["repair_cost"] = round(self.repair_cost, 2)
        figures["busy"] = self.units_made > 0
        figures["changing_over"] = self.changeover_units > 0
        return figures


@dataclass
class _FamilyTick:
    """What one product family's orders and stock came to at one tick of the clock."""

    units_ordered: int = 0  # of the orders that arrived at the tick
    units_shipped: int = 0
    units_lost: int = 0  # units of its stock orders that stock couldn't fill
    stock: int = 0  # at the end of the tick
    holding_cost: float = 0.0
    open_orders: int = 0  # at the end of the tick
    late_orders: int = 0  # open at the end of the tick and due at it or before

    def report(self) -> dict[str, Any]:
        """The figures as `last_families` holds them, money to the cent."""
        return asdict(self) | {"holding_cost": round(self.holding_cost, 2)}


class EmulatedPlant:
    """The emulated plant (see the module's docstring), behind the `Plant` interface.

    `history`, if given, is where the plant records what happens; the plant
    stores what defines its run in it at once.
    """

    applies_actions = True

    def __init__(
        self, config: PlantConfig, seed: int | None = None, history: History | None = None
    ) -> None:
        self.config = config
        self.seed = seed if seed is not None else int.from_bytes(os.urandom(4), "big")
        self.history = history
        self.order_source: OrderSource = source(config, self.seed)
        self.clock = 0
        self.cash = config.starting_cash
        self.last_tick: dict[str, Any] = {}  # the most recent tick's totals
        # The most recent tick's figures for each machine (see `_MachineTick.report`) and
        # each family (see `_FamilyTick`).
        self.last_machines: dict[str, dict[str, Any]] = {}
        self.last_families: dict[str, dict[str, Any]] = {}
        self._machines = {machine.name: _Machine(machine) for machine in config.machines}
        self._jobs: dict[str, _Job] = {}  # queued, held and running, by id
        self._jobs_made = 0  # jobs queued so far, which numbers them
        self._open: dict[str, Order] = {}  # open orders by id, in the order they arrived
        self._job_of: dict[str, str] = {}  # an assigned open order's id -> its job's id
        self._stock: dict[str, int] = {}  # sku -> units, only SKUs that have stock
        self._totals = _Totals(tick=0)
        self._records = {name: _MachineTick() for name in self._machines}
        self._family_records = {family.name: _FamilyTick() for family in config.families}
        # The history rows of the orders and jobs new or changed since the last write that
        # succeeded: they are kept until a write stores them.
        self._order_rows: dict[str, dict[str, Any]] = {}
        self._job_rows: dict[str, dict[str, Any]] = {}
        if history is not None:
            history.log_run_info(self._run_info())
        self._receive(self.order_source.arrivals(0))

    def _run_info(self) -> dict[str, Any]:
        """What defines the run, for the history."""
        config = self.config
        return {
            "seed": self.seed,
            "config": config.name,
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "starting_cash": config.starting_cash,
            "skus": config.sku_count,
            "families": len(config.families),
            "groups": len(config.groups),
            "machines": len(config.machines),
        }

    # --- The state feed ---

    def snapshot(self) -> Snapshot:
        """The plant's current state."""
        finishes = self._expected_finishes()
        return Snapshot(
            tick=self.clock,
            cash=self.cash,
            stock=dict(self._stock),
            orders=tuple(self._order_view(order, finishes) for order in self._open.values()),
            jobs=tuple(
                self._job_view(job, finishes)
                for machine in self._machines.values()
                for job in machine.queue
            ),
            machines=tuple(_machine_view(machine) for machine in self._machines.values()),
            last_tick=dict(self.last_tick),
        )

    def forecast(self) -> dict[int, dict[str, float]]:
        """The forecast for the coming ticks: tick -> family -> expected units ordered.

        It covers `forecast_horizon` ticks, and asking twice in a tick gives the
        same numbers. Orders replayed from a file have no forecast past its end.
        """
        now = self.clock
        ticks = range(now + 1, now + self.config.forecast_horizon + 1)
        forecasts = {tick: self.order_source.expected(now, tick) for tick in ticks}
        return {tick: units for tick, units in forecasts.items() if units}

    # --- What the control loop needs besides ---

    def check_run(self, ticks: int) -> None:
        """Raise OrderError (a ValueError) if the orders end before `ticks` more ticks.

        A tick at clock `c` takes the orders of tick `c + 1`, so an order history
        whose last tick is `last` allows `last − c` more ticks. Synthetic orders
        never end.
        """
        last = self.order_source.last_tick
        if last is not None and self.clock + ticks > last:
            raise OrderError(
                f"A run of {plural(ticks, 'tick')} from tick {self.clock} needs orders up to "
                f"tick {self.clock + ticks}, and the order history ends at tick {last}: "
                f"run at most {plural(max(0, last - self.clock), 'tick')}."
            )

    def stalled_reason(self) -> str | None:
        """Why no money can come into the plant any more, in words, or None while it can.

        That is when nothing is in stock to sell, no running job can go on (each
        is on a broken machine whose repair the cash can't pay), and no job can be
        paid for: the cash doesn't cover the materials of a single unit of any
        family on a machine that works, or the repair and that unit on a broken
        one. A queued job costs at least that unit, so none of them can start.
        """
        machines = self._machines.values()
        if self._stock or any(self._can_work(m) for m in machines if m.running):
            return None
        cheapest: dict[str, float] = {}  # group -> the cheapest materials of a unit made in it
        for family in self.config.families:
            cheapest[family.group] = min(cheapest.get(family.group, math.inf), family.unit_cost)
        for machine in machines:
            repair = machine.config.repair_cost if machine.broken else 0.0
            if self.cash >= cheapest.get(machine.config.group, math.inf) + repair:
                return None
        return (
            f"nothing is in stock to sell, no job can go on, and the cash ({dollars(self.cash)}) "
            "can't pay for the materials of a single unit on any machine, with the repair of "
            "a broken one"
        )

    def _can_work(self, machine: _Machine) -> bool:
        """Whether the machine isn't broken, or the cash can pay for its repair."""
        cost = machine.config.repair_cost
        return not machine.broken or cost <= 0 or self.cash >= cost

    def clone(self) -> "EmulatedPlant":
        """An independent copy of the plant as it is now, that writes no history.

        It has the same seed, tick and state, so given the same actions its
        future matches this plant's: orders and breakdowns come from the same
        seeded generators. It shares the config and the order source, which
        never change; everything else is copied.
        """
        # deepcopy uses what its memo already maps an object to: so the copy
        # gets no history, and this plant's own config and order source.
        shared = {
            id(self.history): None,
            id(self.config): self.config,
            id(self.order_source): self.order_source,
        }
        return copy.deepcopy(self, shared)

    def rules_text(self) -> str:
        """How the plant works, in words, with plant-wide numbers (see `plant/rules_text.py`)."""
        return rules_text(self.config, self.order_source)

    def log_issue(self, category: str, description: str) -> str:
        """Record a request the control logic can't carry out, in the log."""
        _logger.warning("[%s] %s", category, description)
        return "LOGGED"

    def _expected_finishes(self) -> dict[str, int | None]:
        """Each job's expected finish, by id: one walk through each machine's queue."""
        return {
            job: finish
            for machine in self._machines.values()
            for job, finish in self._queue_finishes(machine).items()
        }

    def _queue_finishes(self, machine: _Machine) -> dict[str, int | None]:
        """The tick each job in a machine's queue would finish in, if nothing broke (a broken
        machine counts as repaired now) and cash sufficed.

        The capacity the jobs use from the start of the current tick adds up in
        queue order: the running job's changeover and units left, then each job
        that isn't held, with its changeover after the job before it. A job
        finishes in the tick in which that sum reaches its last unit. A held job
        has none (None), and the jobs after it go ahead of it.
        """
        finishes: dict[str, int | None] = {}
        units, family = 0, machine.last_family  # capacity used so far, and its last family
        for job in machine.queue:
            if job.held:
                finishes[job.id] = None
                continue
            if job.running:
                units += job.changeover_left + job.qty - job.made
            else:
                units += machine.changeover(job.family, family) + job.qty
            family = job.family
            finishes[job.id] = self.clock + math.ceil(units / machine.config.rate) - 1
        return finishes

    def _order_view(self, order: Order, finishes: dict[str, int | None]) -> OrderView:
        job = self._job_of.get(order.id)
        return OrderView(
            id=order.id,
            sku=order.sku,
            family=order.family,
            kind=order.kind,
            qty=order.qty,
            placed_at=order.placed_at,
            due_at=order.due_at,
            price=order.price,
            rush=order.rush,
            job=job,
            expected_finish=None if job is None else finishes[job],
        )

    def _job_view(self, job: _Job, finishes: dict[str, int | None]) -> JobView:
        return JobView(
            id=job.id,
            machine=job.machine,
            sku=job.sku,
            family=job.family,
            qty=job.qty,
            orders=tuple(job.orders),
            state=job.state,
            due_at=min((self._open[order].due_at for order in job.orders), default=None),
            expected_finish=finishes[job.id],
        )

    # --- Actions: the write-back path ---

    def apply(self, action: Action) -> ActionResult:
        """Perform an action, or refuse it with a message saying why.

        Each kind of action is handled by the method of the same name with a
        leading underscore, called with the action's arguments.
        """
        try:
            _check_arguments(action)
            return getattr(self, f"_{action.kind}")(**action.args)
        except _Refused as refusal:
            return ActionResult(False, str(refusal))

    def _queue_job(
        self, machine: Any, sku: Any, qty: Any, orders: Any, position: Any = None
    ) -> ActionResult:
        used = self._machine(machine)
        family = self._family_on(_text(sku, "sku"), used)
        qty = _whole(qty, "qty", least=1)
        assigned = self._assignable(orders, sku)
        needed = sum(order.qty for order in assigned)
        if qty < needed:
            raise _Refused(
                f"{plural(qty, 'unit')} don't cover the {plural(needed, 'unit')} its orders "
                "need: a job makes at least its orders' units."
            )
        position = None if position is None else _whole(position, "position", least=0)
        self._jobs_made += 1
        orders = [o.id for o in assigned]
        job = _Job(f"J{self._jobs_made}", used.name, sku, family.name, qty, orders, self.clock)
        at = used.insert(job, position)
        self._jobs[job.id] = job
        for order in assigned:
            self._job_of[order.id] = job.id
        self._log_job(job)
        return ActionResult(
            True,
            f"Job {job.id} queued on {used.name} at position {at}: "
            f"{plural(qty, 'unit')} of {sku} {_made_for(job.orders)}.",
        )

    def _cancel_job(self, job: Any) -> ActionResult:
        cancelled = self._job(job)
        if cancelled.running:
            raise _Refused(
                f"Job {cancelled.id} is running on {cancelled.machine}: "
                "a running job can't be cancelled."
            )
        self._machines[cancelled.machine].queue.remove(cancelled)
        del self._jobs[cancelled.id]
        for order in cancelled.orders:
            del self._job_of[order]
        self._log_job(cancelled, status="cancelled", cancelled_at=self.clock)
        unassigned = f"; {names(cancelled.orders)} unassigned again" if cancelled.orders else ""
        return ActionResult(True, f"Job {cancelled.id} cancelled{unassigned}.")

    def _move_job(self, job: Any, machine: Any, position: Any) -> ActionResult:
        moved = self._job(job)
        if moved.running:
            raise _Refused(
                f"Job {moved.id} is running on {moved.machine}: a running job can't be moved."
            )
        target = self._machine(machine)
        self._check_group(target, self.config.family(moved.family), f"job {moved.id}")
        position = _whole(position, "position", least=0)
        self._machines[moved.machine].queue.remove(moved)
        at = target.insert(moved, position)
        moved.machine = target.name
        self._log_job(moved)
        return ActionResult(True, f"Job {moved.id} moved to {target.name} at position {at}.")

    def _hold_job(self, job: Any) -> ActionResult:
        held = self._job(job)
        if held.running:
            raise _Refused(
                f"Job {held.id} is running on {held.machine}: only a queued job can be held."
            )
        if held.held:
            raise _Refused(f"Job {held.id} is already held.")
        held.held = True
        self._log_job(held)
        return ActionResult(True, f"Job {held.id} held: {held.machine} skips it until released.")

    def _release_job(self, job: Any) -> ActionResult:
        released = self._job(job)
        if not released.held:
            raise _Refused(f"Job {released.id} isn't held.")
        released.held = False
        self._log_job(released)
        return ActionResult(
            True, f"Job {released.id} released: {released.machine} makes it in its turn."
        )

    def _repair_machine(self, machine: Any) -> ActionResult:
        fixed = self._machine(machine)
        cost = fixed.config.repair_cost
        if cost > 0 and self.cash < cost:
            raise _Refused(
                f"Not enough cash to repair {fixed.name}: the repair costs {dollars(cost)} "
                f"and the cash is {dollars(self.cash)}."
            )
        self._add_cash(-cost)
        fixed.health, fixed.broken = 100.0, False
        self._totals.repairs += 1
        self._totals.repair_cost += cost
        record = self._records[fixed.name]
        record.repairs += 1
        record.repair_cost += cost
        return ActionResult(True, f"{fixed.name} repaired for {dollars(cost)}: health 100%.")

    def _job(self, job: Any) -> _Job:
        found = self._jobs.get(_text(job, "job"))
        if found is None:
            raise _Refused(f"No job {job!r} is queued, held or running.")
        return found

    def _machine(self, machine: Any) -> _Machine:
        found = self._machines.get(_text(machine, "machine"))
        if found is None:
            raise _Refused(f"No machine is named {machine!r}.")
        return found

    def _family_on(self, sku: str, machine: _Machine) -> FamilyConfig:
        """The SKU's family, which the machine must be able to make."""
        if not self.config.has_sku(sku):
            raise _Refused(f"No SKU is named {sku!r}.")
        family = self.config.family_of(sku)
        self._check_group(machine, family, sku)
        return family

    def _check_group(self, machine: _Machine, family: FamilyConfig, what: str) -> None:
        """Refuse a machine outside the group that makes the family; `what` names the work."""
        group = family.group
        if machine.config.group != group:
            makers = names([m.name for m in self.config.machines_of(group)])
            raise _Refused(
                f"{machine.name} is in group {machine.config.group}, and {what} of family "
                f"{family.name} is made in group {group}, on {makers}."
            )

    def _assignable(self, orders: Any, sku: str) -> list[Order]:
        """The open orders a new job of the SKU can be made for: each named once, of the SKU,
        and not assigned to another job."""
        if not isinstance(orders, list | tuple) or not all(isinstance(o, str) for o in orders):
            raise _Refused(f"orders must be a list of order ids, not {orders!r}.")
        if len(set(orders)) < len(orders):
            raise _Refused("orders names an order more than once.")
        return [self._assignable_order(order, sku) for order in orders]

    def _assignable_order(self, order_id: str, sku: str) -> Order:
        order = self._open.get(order_id)
        if order is None:
            raise _Refused(f"No open order is named {order_id!r}.")
        if order.sku != sku:
            raise _Refused(f"Order {order_id} is for {order.sku}, not {sku}: a job makes one SKU.")
        if order_id in self._job_of:
            raise _Refused(f"Order {order_id} is already assigned to job {self._job_of[order_id]}.")
        return order

    # --- The tick ---

    def tick(self) -> None:
        """Move the plant on by one tick (see the module's docstring for what happens).

        The next tick's orders are asked for first, so an order history that
        ends raises OrderError (a ValueError) before anything changes.
        """
        arrivals = self.order_source.arrivals(self.clock + 1)
        finished: list[_Job] = []
        for machine in self._machines.values():
            self._break_down(machine)
            finished += self._work(machine)
        for job in finished:
            self._deliver(job)
        self._cancel_overdue()
        self._pay_running_and_holding()
        self.last_tick = self._close_tick()
        self.clock += 1
        self._totals = _Totals(tick=self.clock)
        self._records = {name: _MachineTick() for name in self._machines}
        self._family_records = {name: _FamilyTick() for name in self._family_records}
        self._receive(arrivals)
        self._log_tick()

    def _break_down(self, machine: _Machine) -> None:
        """A machine that isn't broken may break down, by its config's chance at its health.

        The draw for a machine and tick comes from a generator of its own, so it
        doesn't depend on anything else drawn.
        """
        chance = machine.config.breakdown.chance(machine.health)
        if machine.broken or chance <= 0:
            return
        draw = random.Random(f"{self.seed}:breakdown:{machine.name}:{self.clock}").random()
        if draw < chance:
            machine.broken = True
            self._records[machine.name].broke_down = True
            self._totals.breakdowns += 1

    def _work(self, machine: _Machine) -> list[_Job]:
        """A machine's work for the tick: its capacity spent on one job at a time, in queue
        order; returns the jobs it finished."""
        record = self._records[machine.name]
        if machine.broken:
            record.broken = True
            return []
        finished = []
        capacity = machine.config.rate
        while capacity and (job := machine.running or self._start(machine)):
            capacity = self._make(job, capacity, record)
            if job.made == job.qty:
                finished.append(self._finish(machine, job))
        wear = record.units_made * machine.config.wear_per_unit
        machine.health = max(0.0, round(machine.health - wear, 2))
        return finished

    def _make(self, job: _Job, capacity: int, record: _MachineTick) -> int:
        """Spend capacity on a running job: its changeover, then its units; returns the
        capacity left."""
        changing = min(capacity, job.changeover_left)
        made = min(capacity - changing, job.qty - job.made)
        job.changeover_left -= changing
        job.made += made
        record.changeover_units += changing
        record.units_made += made
        self._totals.units_made += made
        return capacity - changing - made

    def _finish(self, machine: _Machine, job: _Job) -> _Job:
        """Take a finished job off its machine's queue."""
        machine.queue.pop(0)
        del self._jobs[job.id]
        self._totals.jobs_finished += 1
        self._log_job(job, status="finished", finished_at=self.clock)
        return job

    def _start(self, machine: _Machine) -> _Job | None:
        """Start the first job in the queue that isn't held, paying its materials and setting
        its changeover; None when there is none, or cash is short and it waits."""
        job = next((job for job in machine.queue if not job.held), None)
        if job is None:
            return None
        cost = round(job.qty * self.config.family(job.family).unit_cost, 2)
        if self.cash < cost:
            return None
        self._add_cash(-cost)
        self._totals.materials_cost += cost
        self._totals.jobs_started += 1
        job.running, job.started_at, job.materials_cost = True, self.clock, cost
        job.changeover_left = machine.changeover(job.family, machine.last_family)
        machine.queue.remove(job)
        machine.queue.insert(0, job)
        machine.last_family = job.family
        self._log_job(job)
        return job

    def _deliver(self, job: _Job) -> None:
        """A finished job's units: to its orders, earliest due first, then to stock."""
        units = job.qty
        for order in sorted((self._open[o] for o in job.orders), key=lambda o: o.due_at):
            del self._job_of[order.id]
            if order.qty <= units:
                units -= order.qty
                del self._open[order.id]
                self._sell(order, order.qty, job.id)
        self._add_stock(job.sku, units)

    def _cancel_overdue(self) -> None:
        """Cancel each open order `cancel_after` ticks past due: it pays nothing, and leaves
        its job, if any."""
        overdue = [order for order in self._open.values() if self._overdue(order)]
        for order in overdue:
            del self._open[order.id]
            job = self._job_of.pop(order.id, None)
            if job is not None:
                self._jobs[job].orders.remove(order.id)
            self._totals.orders_cancelled += 1
            self._log_order(order, "cancelled", job=job, cancelled_at=self.clock)

    def _overdue(self, order: Order) -> bool:
        cancel_after = self.config.family(order.family).cancel_after
        return cancel_after is not None and self.clock - order.due_at >= cancel_after

    def _pay_running_and_holding(self) -> None:
        """The tick's running cost, and the holding cost of every unit in stock; each family's
        record takes its stock and its holding cost."""
        holding = 0.0
        for sku, units in self._stock.items():
            family = self.config.family_of(sku)
            cost = units * family.holding_cost_per_tick
            record = self._family_records[family.name]
            record.stock += units
            record.holding_cost += cost
            holding += cost
        running = self.config.running_cost_per_tick
        self._add_cash(-(running + holding))
        self._totals.running_cost += running
        self._totals.holding_cost += holding

    def _close_tick(self) -> dict[str, Any]:
        """The tick's totals, with the cash, stock and queues at its end; each machine's
        figures go to `last_machines`, and each family's to `last_families`."""
        for machine in self._machines.values():
            self._records[machine.name].health = machine.health
        self.last_machines = {name: record.report() for name, record in self._records.items()}
        self._count_open_orders()
        self.last_families = {
            name: record.report() for name, record in self._family_records.items()
        }
        totals = self._totals
        totals.cash = self.cash
        totals.units_in_stock = sum(self._stock.values())
        running = sum(machine.running is not None for machine in self._machines.values())
        totals.jobs_queued = len(self._jobs) - running
        return totals.report()

    def _count_open_orders(self) -> None:
        """Each family's open orders at the end of the tick, and those that are late: due at
        the tick or before, so they can no longer ship on time."""
        for order in self._open.values():
            record = self._family_records[order.family]
            record.open_orders += 1
            record.late_orders += order.due_at <= self.clock

    def _receive(self, arrivals: tuple[Order, ...]) -> None:
        """New orders: a stock order filled from stock as far as it goes, the rest lost; a
        made-to-order order shipped at once when stock covers all of it, else open."""
        for order in arrivals:
            self._totals.orders_placed += 1
            self._family_records[order.family].units_ordered += order.qty
            in_stock = self._stock.get(order.sku, 0)
            if order.kind == "stock":
                self._fill(order, in_stock)
            elif in_stock >= order.qty:
                self._add_stock(order.sku, -order.qty)
                self._sell(order, order.qty)
            else:
                self._open[order.id] = order
                self._log_order(order, "open")

    def _fill(self, order: Order, in_stock: int) -> None:
        """A stock order, filled from stock as far as it goes; the rest of its units are lost."""
        filled = min(in_stock, order.qty)
        lost = order.qty - filled
        self._totals.units_lost += lost
        self._family_records[order.family].units_lost += lost
        if filled:
            self._add_stock(order.sku, -filled)
            self._sell(order, filled)
        else:
            self._log_order(order, "lost", units_lost=lost)

    def _sell(self, order: Order, units: int, job: str | None = None) -> None:
        """Ship units of an order (from `job`, or else from stock) and take their price, less
        the late penalty: `late_penalty` of it for every tick late, never below zero. The
        units of a stock order that stock couldn't fill are lost."""
        revenue = round(units * order.price, 2)
        late = max(0, self.clock - order.due_at)
        share = late * (self.config.family(order.family).late_penalty or 0.0)
        penalty = round(revenue * min(1.0, share), 2)
        self._add_cash(revenue - penalty)
        totals = self._totals
        totals.revenue += revenue
        totals.penalties += penalty
        totals.orders_shipped += 1
        totals.units_shipped += units
        if late:
            totals.orders_shipped_late += 1
        self._family_records[order.family].units_shipped += units
        figures = {"units_filled": units, "units_lost": order.qty - units, "penalty": penalty}
        self._log_order(
            order, "shipped", job=job, shipped_at=self.clock, revenue=revenue, **figures
        )

    def _add_stock(self, sku: str, units: int) -> None:
        left = self._stock.get(sku, 0) + units
        if left:
            self._stock[sku] = left
        else:
            self._stock.pop(sku, None)

    def _add_cash(self, amount: float) -> None:
        self.cash = round(self.cash + amount, 2)

    # --- The history ---

    def _log_order(self, order: Order, status: str, **figures: Any) -> None:
        """Keep the order's history row, with its status and the figures given (the others
        as for an order not shipped); the row kept last is the one written."""
        if self.history is None:
            return
        group = self.config.family(order.family).group
        row = asdict(order) | {"machine_group": group, "status": status}
        self._order_rows[order.id] = row | _NOT_SHIPPED | figures

    def _log_job(self, job: _Job, **ending: Any) -> None:
        """Keep the job's history row as the job is now, or with how it ended: `status` and
        `finished_at` or `cancelled_at`."""
        if self.history is None:
            return
        self._job_rows[job.id] = {
            "id": job.id,
            "machine": job.machine,
            "machine_group": self._machines[job.machine].config.group,
            "family": job.family,
            "sku": job.sku,
            "qty": job.qty,
            "orders": len(job.orders),
            "status": job.state,
            "queued_at": job.queued_at,
            "started_at": job.started_at,
            "finished_at": None,
            "cancelled_at": None,
            "materials_cost": job.materials_cost,
            **ending,
        }

    def _log_tick(self) -> None:
        """Write the tick just closed to the history, with the orders and jobs new or changed
        since the last write that succeeded; a plant without a history writes nothing.

        The order and job rows are kept until a write succeeds, so a failed write's rows go
        out with the next tick's.
        """
        if self.history is None:
            return
        tick = self.last_tick["tick"]
        families = [
            {"tick": tick, "family": f.name, "kind": f.kind, "machine_group": f.group}
            | self.last_families[f.name]
            for f in self.config.families
        ]
        machines = [
            {"tick": tick, "machine": m.name, "machine_group": m.group, "rate": m.rate}
            | self.last_machines[m.name]
            for m in self.config.machines
        ]
        orders, jobs = list(self._order_rows.values()), list(self._job_rows.values())
        if self.history.log_tick(TickLog((self.last_tick,), families, machines, orders, jobs)):
            self._order_rows, self._job_rows = {}, {}


def _machine_view(machine: _Machine) -> MachineView:
    return MachineView(
        name=machine.name,
        group=machine.config.group,
        rate=machine.config.rate,
        health=machine.health,
        broken=machine.broken,
        last_family=machine.last_family,
        queue=tuple(job.id for job in machine.queue),
    )


def _check_arguments(action: Action) -> None:
    """Refuse an unknown kind of action, or one without the arguments it needs or with others."""
    if action.kind not in ACTION_KINDS:
        raise _Refused(f"Unknown action {action.kind!r}: the actions are {names(ACTION_KINDS)}.")
    needed, optional = _ARGUMENTS[action.kind]
    given = list(action.args)
    if all(name in given for name in needed) and all(n in needed + optional for n in given):
        return
    may = f", and may take {names(optional)}" if optional else ""
    got = names([str(name) for name in given]) if given else "none"
    raise _Refused(f"{action.kind} needs {names(needed)}{may}; it got {got}.")


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise _Refused(f"{what} must be a name, not {value!r}.")
    return value


def _whole(value: Any, what: str, least: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < least:
        raise _Refused(f"{what} must be a whole number, {least} or more, not {value!r}.")
    return value


def _made_for(orders: list[str]) -> str:
    """Who a job is for, in words: 'for O3-1 and O4-2', or 'for stock'."""
    return f"for {names(orders)}" if orders else "for stock"
