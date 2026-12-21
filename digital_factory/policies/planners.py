"""The dispatch planners: each tick they schedule every order onto the machine queues.

Every plan takes three steps, shared by all the planners here:

1. Repairs: each broken machine, and then each machine below its
   `below_health` that has no running job, while the cash covers the repair;
   the repairs planned before it count against the cash.
2. Jobs for orders: the open make-to-order orders in no job are grouped by
   SKU into one job per SKU, made for all of them (an order is never split, so
   its `qty` is their units). The jobs go out by their earliest due tick, then
   in the order their first orders arrived, each to the machine of its
   family's group with the least queued work.
3. Jobs for stock: a stock SKU's expected demand per tick is its family's
   forecast per tick (the mean over the forecast's ticks) times the SKU's
   share of the family's orders, and its target is the family's stock cover
   (ticks, a planner setting) times that. When the SKU's stock plus the units
   of its jobs fall short of the target, a job for the shortfall goes to the
   machine of the group with the least queued work.

A machine's queued work is counted in ticks: until the last of its jobs that
isn't held is expected to finish, plus, for each job the plan gives it, its
changeover and units over the machine's rate. Ties go to the first machine in
config order. A broken machine the plan doesn't repair gets a new job only
when every machine of its group is down.

The planners differ only in where a new job goes in its machine's queue
(`DispatchPlanner.position`): `first_come` puts it at the end. A planner never
moves a job once it is queued: that is left to the review.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from digital_factory.plant.config import MachineConfig, PlantConfig, names, plural
from digital_factory.plant.interface import Action, OrderView, Snapshot
from digital_factory.policies.base import Forecast, Plan, Planner, PlannerSettings

# Leeway for a target that floating point puts a hair above a whole number of units.
_ROUNDING = 1e-9


@dataclass(frozen=True)
class NewJob:
    """A job a plan queues: units of one SKU, for some open orders or for stock."""

    sku: str
    family: str
    qty: int
    orders: tuple[str, ...]  # the orders' ids; none for a job for stock
    due_at: int | None  # the earliest due tick of its orders; None for a job for stock


@dataclass(frozen=True)
class Slot:
    """A job waiting in a machine's queue (queued or held), as a plan sees it."""

    family: str
    due_at: int | None


@dataclass
class MachinePlan:
    """A machine's queue as a plan builds it up."""

    name: str
    rate: int
    changeover_units: int  # capacity a job of another family than the last spends first
    down: bool = False  # broken, and not repaired by this plan
    work: float = 0.0  # ticks of queued work, the plan's new jobs included
    family: str | None = None  # the family of its last job that isn't held, or else its last
    waiting: list[Slot] = field(default_factory=list)  # after the running job, in queue order

    def add(self, job: NewJob, position: int | None) -> None:
        """Count a new job at a position among the jobs waiting (None: the end)."""
        changeover = 0 if self.family in (None, job.family) else self.changeover_units
        self.work += (changeover + job.qty) / self.rate
        slot = Slot(job.family, job.due_at)
        if position is None or position >= len(self.waiting):
            self.waiting.append(slot)
            self.family = job.family
        else:
            self.waiting.insert(position, slot)


class DispatchPlanner:
    """The three shared steps (see the module's docstring); a subclass names itself and may
    choose where a new job goes in its machine's queue."""

    name = "dispatch"

    def plan(
        self,
        snapshot: Snapshot,
        forecast: Forecast,
        settings: PlannerSettings,
        config: PlantConfig,
    ) -> Plan:
        """The tick's repairs, then a job per SKU with unassigned orders, then the stock jobs."""
        repaired = repairs(snapshot, config)
        machines = machine_plans(snapshot, config, repaired)
        for_orders = jobs_for_orders(snapshot)
        for_stock = jobs_for_stock(snapshot, forecast, settings, config)
        actions = [Action("repair_machine", {"machine": name}) for name in repaired]
        for job in for_orders + for_stock:
            machine = least_loaded(machines, config.machines_of(config.family(job.family).group))
            actions.append(self._queue(machine, job))
        return Plan(tuple(actions), note(for_orders, for_stock, repaired))

    def position(self, machine: MachinePlan, job: NewJob) -> int | None:
        """Where a new job goes among the machine's waiting jobs (0 is next); None: the end."""
        return None

    def _queue(self, machine: MachinePlan, job: NewJob) -> Action:
        """The action that queues the job on the machine, counted in the machine's plan."""
        position = self.position(machine, job)
        machine.add(job, position)
        args = {"machine": machine.name, "sku": job.sku, "qty": job.qty, "orders": list(job.orders)}
        if position is not None:
            args["position"] = position
        return Action("queue_job", args)


class FirstCome(DispatchPlanner):
    """Each new job goes at the end of its machine's queue: first come, first made."""

    name = "first_come"


# The planners by name.
PLANNERS: dict[str, Planner] = {planner.name: planner for planner in (FirstCome(),)}


def repairs(snapshot: Snapshot, config: PlantConfig) -> list[str]:
    """The machines to repair, in order: those broken, then those below their `below_health`
    with no running job; each while the cash left after the repairs before covers it."""
    by_name = {machine.name: machine for machine in config.machines}
    running = {job.machine for job in snapshot.jobs if job.state == "running"}
    broken = [m.name for m in snapshot.machines if m.broken]
    worn = [
        m.name
        for m in snapshot.machines
        if not m.broken and m.name not in running and _worn(by_name[m.name], m.health)
    ]
    cash, repaired = snapshot.cash, []
    for name in broken + worn:
        cost = by_name[name].repair_cost
        if cost <= 0 or cash >= cost:
            repaired.append(name)
            cash -= max(cost, 0.0)
    return repaired


def _worn(machine: MachineConfig, health: float) -> bool:
    """Whether a machine at `health` may break down: below its `below_health`."""
    return machine.breakdown.possible and health < machine.breakdown.below_health


def machine_plans(
    snapshot: Snapshot, config: PlantConfig, repaired: Sequence[str]
) -> dict[str, MachinePlan]:
    """Each machine's queue as the snapshot shows it, by name in config order: one pass over
    the jobs."""
    views = {machine.name: machine for machine in snapshot.machines}
    plans = {
        m.name: MachinePlan(
            name=m.name,
            rate=m.rate,
            changeover_units=m.changeover_ticks * m.rate,
            down=views[m.name].broken and m.name not in repaired,
            family=views[m.name].last_family,
        )
        for m in config.machines
    }
    last_finish: dict[str, int] = {}  # machine -> the expected finish of its last job not held
    for job in snapshot.jobs:
        plan = plans[job.machine]
        if job.state != "running":
            plan.waiting.append(Slot(job.family, job.due_at))
        if job.expected_finish is not None:
            plan.family = job.family
            last_finish[job.machine] = max(job.expected_finish, last_finish.get(job.machine, 0))
    for name, finish in last_finish.items():
        plans[name].work = finish - snapshot.tick + 1
    return plans


def least_loaded(
    machines: Mapping[str, MachinePlan], group: Sequence[MachineConfig]
) -> MachinePlan:
    """The machine of the group with the least queued work, the first in config order on a
    tie; a machine that is down only when all of them are."""
    candidates = [machines[machine.name] for machine in group]
    up = [machine for machine in candidates if not machine.down] or candidates
    return min(up, key=lambda machine: machine.work)


def jobs_for_orders(snapshot: Snapshot) -> list[NewJob]:
    """One job per SKU for the open make-to-order orders in no job, made for all of them: by
    earliest due tick, then in the order their first orders arrived."""
    by_sku: dict[str, list[OrderView]] = {}  # in the order of each SKU's first order
    for order in snapshot.orders:
        if order.job is None and order.kind == "order":
            by_sku.setdefault(order.sku, []).append(order)
    jobs = [
        NewJob(
            sku=sku,
            family=orders[0].family,
            qty=sum(order.qty for order in orders),
            orders=tuple(order.id for order in orders),
            due_at=min(order.due_at for order in orders),
        )
        for sku, orders in by_sku.items()
    ]
    return sorted(jobs, key=lambda job: job.due_at or 0)  # stable: ties keep arrival order


def jobs_for_stock(
    snapshot: Snapshot, forecast: Forecast, settings: PlannerSettings, config: PlantConfig
) -> list[NewJob]:
    """A job for the shortfall of each stock SKU whose stock plus the units of its jobs fall
    short of its cover target, family by family in config order: one pass over the stock
    families' SKUs."""
    in_jobs = units_in_jobs(snapshot)
    jobs = []
    for family in config.families:
        cover = settings.stock_cover.get(family.name, 0)
        if family.kind != "stock" or cover <= 0:
            continue
        covered = cover * demand_per_tick(forecast, family.name)  # the family's target
        for sku in config.skus(family.name):
            have = snapshot.stock.get(sku, 0) + in_jobs.get(sku, 0)
            qty = stock_job_size(covered * config.sku_share(sku), have)
            if qty:
                jobs.append(NewJob(sku, family.name, qty, (), None))
    return jobs


def units_in_jobs(snapshot: Snapshot) -> dict[str, int]:
    """The units of each SKU in the queues (queued, held and running jobs), by SKU."""
    units: dict[str, int] = {}
    for job in snapshot.jobs:
        units[job.sku] = units.get(job.sku, 0) + job.qty
    return units


def demand_per_tick(forecast: Forecast, family: str) -> float:
    """A family's expected units ordered per tick: the mean over the forecast's ticks."""
    if not forecast:
        return 0.0
    return sum(units.get(family, 0.0) for units in forecast.values()) / len(forecast)


def stock_job_size(target: float, have: int) -> int:
    """The units of a job for stock: the shortfall of `have` (stock plus the units of the
    SKU's jobs) below `target`, rounded up; 0 when `have` reaches the target."""
    return max(0, math.ceil(target - have - _ROUNDING))


def note(for_orders: Sequence[NewJob], for_stock: Sequence[NewJob], repaired: Sequence[str]) -> str:
    """What a plan queued and repaired, in a sentence."""
    queued = []
    if for_orders:
        orders = sum(len(job.orders) for job in for_orders)
        units = sum(job.qty for job in for_orders)
        queued.append(
            f"{plural(len(for_orders), 'job')} for {plural(orders, 'order')} "
            f"({plural(units, 'unit')})"
        )
    if for_stock:
        units = sum(job.qty for job in for_stock)
        queued.append(f"{plural(len(for_stock), 'job')} for stock ({plural(units, 'unit')})")
    parts = [f"queued {' and '.join(queued)}"] if queued else []
    if repaired:
        parts.append(f"repaired {names(repaired)}")
    if not parts:
        return "Nothing to queue or repair."
    sentence = "; ".join(parts)
    return f"{sentence[0].upper()}{sentence[1:]}."
