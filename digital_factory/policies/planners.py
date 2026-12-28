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
   of its jobs fall short of the target, it gets a job for the shortfall or for
   the largest order the family takes, whichever is more: a lot worth its
   changeover. A SKU whose target is under `MIN_STOCK_TARGET` units gets none;
   raising its family's cover raises its target. The job goes to the machine of
   the group with the least queued work.

A person may have locked jobs (`PlannerSettings.locks`, see
`policies/locks.py`), and a plan leaves each of them its place and what it
uses:

- A new job never goes where more waiting jobs would be made before a locked one
  than its lock allows: it goes behind that job instead.
- The cash for the materials of the locked jobs that haven't started is set
  aside. A machine below its `below_health` is repaired, and then a job for
  stock is queued, only while the cash left after it covers their cost, each
  counted against it in turn. A broken machine is repaired first, with all the
  cash: a locked job may be waiting for it. While no cash is set aside, jobs for
  stock are queued whatever the cash.
- Their work and changeovers count in their machine's queued work, and their
  units towards their orders and their SKU's stock, as every queued job's do.

A machine's queued work is counted in ticks: until the last of its jobs that
isn't held is expected to finish, plus, for each job the plan gives it, its
units and the changeovers it adds over the machine's rate. Ties go to the
first machine in config order. A broken machine the plan doesn't repair gets
a new job only when every machine of its group is down.

The planners differ in where a new job goes in its machine's queue
(`DispatchPlanner.position`):

- `first_come`: at the end.
- `earliest_due`: before the first waiting job that is due later.
- `family_batch`: right after the last job of its family on the machine (its
  running job included, held jobs not) that is due within `BATCH_WINDOW`
  ticks of it, which saves a changeover; with none, as `earliest_due`.

`family_batch` also chooses the machine its own way
(`DispatchPlanner.choose_machine`): among the group's machines whose queued
work is within `BATCH_SLACK` ticks of the least, it prefers one where the new
job saves a changeover, because it holds such a job of the family or because
it is idle and made the family last. Of several it takes the one with the
least queued work; with none, the shared rule stands.

A job is due at its orders' earliest due tick. A job of a stock family is due
at the tick its SKU's stock runs out at the expected demand of step 3: now
plus the stock over the demand per tick, rounded down. A job with no due tick
(no demand, or a made-to-order job whose orders were all cancelled) counts as
due last, and a new one goes at the end. Held jobs compare by their due tick
like the others. The planners here never move a job once it is queued, nor hold,
release or cancel one: that is left to a person and to the review.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from digital_factory.plant.config import MachineConfig, PlantConfig, names, plural
from digital_factory.plant.interface import Action, JobView, OrderView, Snapshot
from digital_factory.policies.base import Forecast, Plan, Planner, PlannerSettings, standing
from digital_factory.policies.locks import Lock, reserved_cash

# Leeway for a target that floating point puts a hair above a whole number of units.
_ROUNDING = 1e-9

# A stock SKU whose cover target is under this many units gets no job for stock: it sells too
# rarely for a lot to be worth a changeover and the stock it leaves.
MIN_STOCK_TARGET = 0.25

# `family_batch` puts a new job after a job of its family due at most this many ticks before
# or after it.
BATCH_WINDOW = 12

# `family_batch` gives a new job to a machine that saves it a changeover when that machine's
# queued work is at most this many ticks more than the least in the group.
BATCH_SLACK = 10


@dataclass(frozen=True)
class NewJob:
    """A job a plan queues: units of one SKU, for some open orders or for stock."""

    sku: str
    family: str
    qty: int
    orders: tuple[str, ...]  # the orders' ids; none for a job for stock
    due_at: int | None  # its due tick (see the module's docstring); None: due last


@dataclass(frozen=True, eq=False)
class Slot:
    """A job in a machine's queue, as a plan sees it. Each job has one slot in a plan, so a slot
    equals itself only."""

    job: JobView | NewJob  # as the plant shows it, or one this plan queues
    due_at: int | None  # its due tick (see the module's docstring); None: due last
    held: bool = False
    ahead: int | None = None  # for a locked job, the waiting jobs that may be made before it

    @property
    def family(self) -> str:
        return self.job.family


@dataclass
class MachinePlan:
    """A machine's queue as a plan builds it up."""

    name: str
    rate: int
    changeover_units: int  # capacity a job of another family than the last spends first
    down: bool = False  # broken, and not repaired by this plan
    work: float = 0.0  # ticks of queued work, the plan's new jobs included
    started: str | None = None  # the family of the last job it started (its running job's)
    running: Slot | None = None  # its running job, if any
    waiting: list[Slot] = field(default_factory=list)  # after the running job, in queue order

    def add(self, job: NewJob, position: int | None) -> None:
        """Count a new job at a position among the jobs waiting (None or past the end: the
        end): its units, and the changeovers it adds, over the machine's rate."""
        at = len(self.waiting) if position is None else min(position, len(self.waiting))
        before, after = self.neighbours(at)
        added = (
            self.changeover(before, job.family)
            + self.changeover(job.family, after)
            - self.changeover(before, after)
        )
        self.work += (added + job.qty) / self.rate
        self.waiting.insert(at, Slot(job, job.due_at))

    def allowed(self, position: int | None) -> int | None:
        """The position (None: the end) for a new job, or when a locked job has no room for one
        more before it, the first position behind that job."""
        if position is None:
            return None
        made = 0  # the jobs made before the slot: those waiting before it that aren't held
        for index, slot in enumerate(self.waiting):
            if slot.ahead is not None and made >= slot.ahead:
                position = max(position, index + 1)
            made += not slot.held
        return position

    def neighbours(self, at: int) -> tuple[str | None, str | None]:
        """The families of the jobs that aren't held just before and just after a position
        among the waiting jobs: before the first, the last job started; after the last, none."""
        before = next(
            (self.waiting[i].family for i in range(at - 1, -1, -1) if not self.waiting[i].held),
            self.started,
        )
        after = next((slot.family for slot in self.waiting[at:] if not slot.held), None)
        return before, after

    def changeover(self, after: str | None, family: str | None) -> int:
        """The capacity a job of `family` spends changing over after a job of `after`: none
        when either is missing or they are the same family."""
        if after is None or family is None or after == family:
            return 0
        return self.changeover_units


class DispatchPlanner:
    """The three shared steps (see the module's docstring); a subclass names itself, says its
    `rule` in words, and may choose a new job's machine and where it goes in that machine's
    queue."""

    name = "dispatch"
    rule = ""  # what it does with a new job, for `explain`: "<name> puts a new job ..."

    def plan(
        self,
        snapshot: Snapshot,
        forecast: Forecast,
        settings: PlannerSettings,
        config: PlantConfig,
    ) -> Plan:
        """The tick's repairs, then a job per SKU with unassigned orders, then the stock jobs."""
        reserved = reserved_cash(settings.locks, snapshot, config)
        repaired = repairs(snapshot, config, reserved)
        machines = machine_plans(snapshot, forecast, config, repaired, settings.locks)
        for_orders, for_stock = new_jobs(snapshot, forecast, settings, config, repaired)
        actions = repair_actions(repaired)
        for job in for_orders + for_stock:
            machine, position = self.place(machines, job, config)
            actions.append(queue_action(job, machine.name, position))
        return Plan(tuple(actions), note(for_orders, for_stock, repaired))

    def explain(
        self,
        snapshot: Snapshot,
        forecast: Forecast,
        settings: PlannerSettings,
        config: PlantConfig,
        job: str,
    ) -> str:
        """The planner's rule, and where the job stands."""
        return standing(snapshot, settings, job) or (
            f"{self.rule}, and never moves it again. {place_facts(snapshot, forecast, config, job)}"
        )

    def place(
        self, machines: Mapping[str, MachinePlan], job: NewJob, config: PlantConfig
    ) -> tuple[MachinePlan, int | None]:
        """Count a new job in the plan of the machine it goes to. Returns that machine and the
        job's position (None: the end): where `position` puts it, or behind the locked jobs that
        have no room for it."""
        group = config.machines_of(config.family(job.family).group)
        machine = self.choose_machine([machines[m.name] for m in group], job)
        position = machine.allowed(self.position(machine, job))
        machine.add(job, position)
        return machine, position

    def choose_machine(self, group: Sequence[MachinePlan], job: NewJob) -> MachinePlan:
        """The machine of the job's group (in config order) it goes to: the one with the least
        queued work."""
        return least_loaded(group)

    def position(self, machine: MachinePlan, job: NewJob) -> int | None:
        """Where a new job goes among the machine's waiting jobs (0 is next); None: the end."""
        return None


class FirstCome(DispatchPlanner):
    """Each new job goes at the end of its machine's queue: first come, first made."""

    name = "first_come"
    rule = (
        "first_come puts a new job at the end of the queue of the machine with the least queued "
        "work"
    )


class EarliestDue(DispatchPlanner):
    """Each new job goes before the first waiting job that is due later: earliest due, first
    made."""

    name = "earliest_due"
    rule = (
        "earliest_due puts a new job on the machine with the least queued work, before the first "
        "waiting job that is due later"
    )

    def position(self, machine: MachinePlan, job: NewJob) -> int | None:
        """Before the first waiting job due later than the job; None (the end) when none is,
        or when the job has no due tick."""
        if job.due_at is None:
            return None
        for index, slot in enumerate(machine.waiting):
            if slot.due_at is None or slot.due_at > job.due_at:
                return index
        return None


class FamilyBatch(EarliestDue):
    """Each new job goes right after the last job of its family on the machine that is due
    within `BATCH_WINDOW` ticks of it, saving a changeover; with none, as `earliest_due`. Its
    machine is one where it saves a changeover, if one has little enough queued work."""

    name = "family_batch"
    rule = (
        "family_batch puts a new job right after the last job of its family that is due within "
        f"{BATCH_WINDOW} ticks of it, which saves a changeover, or else before the first waiting "
        "job that is due later"
    )

    def choose_machine(self, group: Sequence[MachinePlan], job: NewJob) -> MachinePlan:
        """The machine with the least queued work among those where the job saves a changeover
        and whose queued work is within `BATCH_SLACK` ticks of the group's least; with none,
        the one with the least queued work."""
        least = least_loaded(group)
        saving = [
            machine
            for machine in usable(group)
            if machine.work <= least.work + BATCH_SLACK and saves_changeover(machine, job)
        ]
        return least_loaded(saving) if saving else least

    def position(self, machine: MachinePlan, job: NewJob) -> int | None:
        """Right after the last job it batches with (0 when that is the running job); else
        where `earliest_due` puts it."""
        partner = last_batch_partner(machine, job)
        if partner is None:
            return super().position(machine, job)
        return partner + 1


# The dispatch planners by name. Look a planner up through `policies/registry.py`.
PLANNERS: dict[str, Planner] = {
    planner.name: planner for planner in (FirstCome(), EarliestDue(), FamilyBatch())
}


def saves_changeover(machine: MachinePlan, job: NewJob) -> bool:
    """Whether a new job saves a changeover on the machine: it batches with one of its jobs
    (`last_batch_partner`), or the machine is idle and made the job's family last."""
    idle = machine.running is None and not machine.waiting
    if idle:
        return machine.started == job.family
    return last_batch_partner(machine, job) is not None


def last_batch_partner(machine: MachinePlan, job: NewJob) -> int | None:
    """The index among the machine's waiting jobs of the last one, not held, that a new job
    batches with: of its family, due within `BATCH_WINDOW` ticks of it. -1 when only the
    running job is such a job, None when no job is."""
    for index in range(len(machine.waiting) - 1, -1, -1):
        slot = machine.waiting[index]
        if not slot.held and _batches(slot, job):
            return index
    if machine.running is not None and _batches(machine.running, job):
        return -1
    return None


def _batches(slot: Slot, job: NewJob) -> bool:
    """Whether a job in a queue is of the new job's family and due within `BATCH_WINDOW` ticks
    of it (both must have a due tick)."""
    if slot.family != job.family or slot.due_at is None or job.due_at is None:
        return False
    return abs(slot.due_at - job.due_at) <= BATCH_WINDOW


def repairs(snapshot: Snapshot, config: PlantConfig, reserved: float = 0.0) -> list[str]:
    """The machines to repair, in order: those broken, then those below their `below_health`
    with no running job; each while the cash left after the repairs before covers it, less the
    cash set aside (`reserved`) for a machine that works."""
    by_name = {machine.name: machine for machine in config.machines}
    running = {job.machine for job in snapshot.jobs if job.state == "running"}
    broken = [m.name for m in snapshot.machines if m.broken]
    worn = [
        m.name
        for m in snapshot.machines
        if not m.broken and m.name not in running and may_break_down(by_name[m.name], m.health)
    ]
    cash, repaired = snapshot.cash, []
    for name in broken + worn:
        cost = by_name[name].repair_cost
        if cost <= 0 or cash >= cost + (0.0 if name in broken else reserved):
            repaired.append(name)
            cash -= max(cost, 0.0)
    return repaired


def repair_costs(machines: Sequence[str], config: PlantConfig) -> float:
    """What repairing these machines costs, in $."""
    return sum(max(m.repair_cost, 0.0) for m in config.machines if m.name in machines)


def may_break_down(machine: MachineConfig, health: float) -> bool:
    """Whether a machine at `health` may break down: below its `below_health`."""
    return machine.breakdown.possible and health < machine.breakdown.below_health


def machine_plans(
    snapshot: Snapshot,
    forecast: Forecast,
    config: PlantConfig,
    repaired: Sequence[str],
    locks: Sequence[Lock] = (),
) -> dict[str, MachinePlan]:
    """Each machine's queue as the snapshot shows it, with each job's due tick and lock, by name
    in config order: one pass over the jobs."""
    ahead = {lock.job: lock.ahead for lock in locks}
    views = {machine.name: machine for machine in snapshot.machines}
    plans = {
        m.name: MachinePlan(
            name=m.name,
            rate=m.rate,
            changeover_units=m.changeover_ticks * m.rate,
            down=views[m.name].broken and m.name not in repaired,
            started=views[m.name].last_family,
        )
        for m in config.machines
    }
    demand = stock_demand(forecast, config)
    last_finish: dict[str, int] = {}  # machine -> the expected finish of its last job not held
    for job in snapshot.jobs:
        plan = plans[job.machine]
        due = due_tick(job, snapshot, demand, config)
        slot = Slot(job, due, job.state == "held", ahead.get(job.id))
        if job.state == "running":
            plan.running = slot
        else:
            plan.waiting.append(slot)
        if job.expected_finish is not None:
            last_finish[job.machine] = max(job.expected_finish, last_finish.get(job.machine, 0))
    for name, finish in last_finish.items():
        plans[name].work = finish - snapshot.tick + 1
    return plans


def usable(group: Sequence[MachinePlan]) -> Sequence[MachinePlan]:
    """The machines of a group that aren't down; all of them when every one is."""
    return [machine for machine in group if not machine.down] or group


def least_loaded(group: Sequence[MachinePlan]) -> MachinePlan:
    """The machine of the group with the least queued work, the first in config order on a
    tie; a machine that is down only when all of them are."""
    return min(usable(group), key=lambda machine: machine.work)


def due_tick(
    job: JobView, snapshot: Snapshot, demand: Mapping[str, float], config: PlantConfig
) -> int | None:
    """A queued job's due tick: its orders' earliest; for a job of a stock family, the tick its
    SKU's stock runs out (`demand`: each stock family's units per tick); else None."""
    if job.due_at is not None or job.family not in demand:
        return job.due_at
    return run_out_tick(snapshot, job.sku, demand[job.family] * config.sku_share(job.sku))


def run_out_tick(snapshot: Snapshot, sku: str, demand: float) -> int | None:
    """The tick a SKU's stock runs out at `demand` units a tick: now plus its stock over the
    demand, rounded down; None when there is no demand."""
    if demand <= 0:
        return None
    return snapshot.tick + math.floor(snapshot.stock.get(sku, 0) / demand)


def new_jobs(
    snapshot: Snapshot,
    forecast: Forecast,
    settings: PlannerSettings,
    config: PlantConfig,
    repaired: Sequence[str],
) -> tuple[list[NewJob], list[NewJob]]:
    """The jobs a plan queues: those for orders, then those for stock. While cash is set aside
    for locked jobs, only the jobs for stock that the cash left after it and after the plan's
    repairs covers."""
    for_orders = jobs_for_orders(snapshot)
    for_stock = jobs_for_stock(snapshot, forecast, settings, config)
    if reserved := reserved_cash(settings.locks, snapshot, config):
        left = snapshot.cash - repair_costs(repaired, config) - reserved
        for_stock = affordable(for_stock, left, config)
    return for_orders, for_stock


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
    """A job (sized by `stock_job_size`) for each stock SKU whose stock plus the units of its
    jobs fall short of its cover target, family by family in config order, each due when its
    SKU's stock runs out: one pass over the stock families' SKUs."""
    in_jobs = units_in_jobs(snapshot)
    jobs = []
    for family in config.families:
        cover = settings.stock_cover.get(family.name, 0)
        if family.kind != "stock" or cover <= 0:
            continue
        demand = demand_per_tick(forecast, family.name)
        for sku in config.skus(family.name):
            have = snapshot.stock.get(sku, 0) + in_jobs.get(sku, 0)
            share = config.sku_share(sku)
            qty = stock_job_size(cover * demand * share, have, lot=family.qty[1])
            if qty:
                due = run_out_tick(snapshot, sku, demand * share)
                jobs.append(NewJob(sku, family.name, qty, (), due))
    return jobs


def affordable(jobs: Sequence[NewJob], cash: float, config: PlantConfig) -> list[NewJob]:
    """The jobs whose materials the cash covers, in order: each while what is left after those
    before covers it."""
    chosen = []
    for job in jobs:
        cost = job.qty * config.family(job.family).unit_cost
        if cash >= cost:
            chosen.append(job)
            cash -= cost
    return chosen


def units_in_jobs(snapshot: Snapshot) -> dict[str, int]:
    """The units of each SKU in the queues (queued, held and running jobs), by SKU."""
    units: dict[str, int] = {}
    for job in snapshot.jobs:
        units[job.sku] = units.get(job.sku, 0) + job.qty
    return units


def stock_demand(forecast: Forecast, config: PlantConfig) -> dict[str, float]:
    """Each stock family's expected units ordered per tick (`demand_per_tick`)."""
    return {f.name: demand_per_tick(forecast, f.name) for f in config.families if f.kind == "stock"}


def demand_per_tick(forecast: Forecast, family: str) -> float:
    """A family's expected units ordered per tick: the mean over the forecast's ticks."""
    if not forecast:
        return 0.0
    return sum(units.get(family, 0.0) for units in forecast.values()) / len(forecast)


def stock_job_size(target: float, have: int, lot: int) -> int:
    """The units of a job for stock: the shortfall of `have` (stock plus the units of the
    SKU's jobs) below `target`, rounded up, and at least `lot`; 0 (no job) when `have` reaches
    the target or the target is under `MIN_STOCK_TARGET`."""
    if target < MIN_STOCK_TARGET:
        return 0
    shortfall = math.ceil(target - have - _ROUNDING)
    return max(shortfall, lot) if shortfall > 0 else 0


def repair_actions(machines: Sequence[str]) -> list[Action]:
    """The actions that repair these machines."""
    return [Action("repair_machine", {"machine": name}) for name in machines]


def queue_action(job: NewJob, machine: str, position: int | None) -> Action:
    """The action that queues a new job on a machine at a position (None: the end)."""
    args = {"machine": machine, "sku": job.sku, "qty": job.qty, "orders": list(job.orders)}
    if position is not None:
        args["position"] = position
    return Action("queue_job", args)


def note(
    for_orders: Sequence[NewJob],
    for_stock: Sequence[NewJob],
    repaired: Sequence[str],
    moved: int = 0,
) -> str:
    """What a plan queued and repaired, and how many jobs it moved, in a sentence."""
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
    if moved:
        parts.append(f"moved {plural(moved, 'job')}")
    if repaired:
        parts.append(f"repaired {names(repaired)}")
    if not parts:
        return "Nothing to queue or repair."
    sentence = "; ".join(parts)
    return f"{sentence[0].upper()}{sentence[1:]}."


def place_facts(snapshot: Snapshot, forecast: Forecast, config: PlantConfig, job: str) -> str:
    """Where a waiting job stands, in a sentence: its due tick, how many jobs are made before it and
    the last of them, and the changeover it needs."""
    for machine in machine_plans(snapshot, forecast, config, ()).values():
        for at, slot in enumerate(machine.waiting):
            if slot.job.id == job:
                made = [before.job.id for before in machine.waiting[:at] if not before.held]
                family, _ = machine.neighbours(at)
                ticks = machine.changeover(family, slot.family) / machine.rate
                place = f"next in line on {machine.name}"
                if made:
                    count = plural(len(made), "waiting job")
                    place = f"behind {count} on {machine.name}, right after {made[-1]},"
                return (
                    f"{job} {due_words(slot.due_at)}, stands {place} and "
                    f"{changeover_words(ticks)} there."
                )
    raise ValueError(f"Job {job} isn't waiting on a machine.")


def due_words(due_at: int | None) -> str:
    """A job's due tick in words, to follow its name."""
    return "has no due tick" if due_at is None else f"is due at tick {due_at}"


def changeover_words(ticks: float) -> str:
    """The changeover a job causes in words, to follow its name."""
    return f"needs {plural(ticks, 'tick')} of changeover" if ticks else "needs no changeover"
