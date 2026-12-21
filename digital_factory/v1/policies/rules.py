"""The three benchmark rules, the yardstick the agent is measured against.

`idle` never acts, `max_production` keeps every machine full, and
`match_forecast` produces what the forecast says will sell. They stand for a
plant's existing control logic. Each is pure (see `policies.base`), and each
keeps its jobs within the plant's limits (free capacity, cash, machine health),
so in normal operation the plant refuses none of its actions.

The rules plan one product at a time, in the config's order. A product's
units go to the machines that make it, one after another, as far as each has
room. The machines that can start it with no changeover come first, so a
machine changes over only when the product doesn't fit elsewhere; within
each group, the machines that make fewer products come first, so a shared
machine stays free for its other products. A product planned after another
sees the machines and the cash as the first product's jobs leave them
(repaired, worn, fuller, last used for that product, and paid for). The
simple plant has one product and one machine. On a plant with several, the
rules' actions name the product and the machine. Order ids are
`<rule>-<tick>-<product>`, with `-<machine>` on a plant with several
machines, unique within a run.

A machine that has broken down is repaired before anything else is done with
it, whenever the cash pays for the repair, even if no job is started on it:
its jobs are paused until then.
"""

import math
from dataclasses import dataclass, replace

from digital_factory.v1.plant.config import MachineConfig, PlantConfig, ProductConfig
from digital_factory.v1.plant.interface import Action, MachineView, Snapshot
from digital_factory.v1.policies.base import Decision, Forecast, Policy

FULL_HEALTH = 100.0  # a repair brings a machine back to full health


@dataclass(frozen=True)
class _Machine:
    """A machine as a rule plans for it: its numbers, its state now and the shift."""

    config: MachineConfig
    view: MachineView
    shift: str

    @property
    def free(self) -> int:
        """Units that can start on it now: its capacity less the units in production."""
        return max(0, self.view.capacity - self.view.in_production)

    def changes_over(self, product: str) -> bool:
        """Whether a job of `product` started on it now takes its changeover time longer."""
        last = self.view.current_product
        return self.config.changeover_ticks > 0 and last is not None and last != product

    def wear(self, qty: int) -> float:
        """The health a job of `qty` units takes from it, rounded as the plant rounds it."""
        return round(qty * self.config.wear_per_unit[self.shift], 1)

    def covered(self, qty: int, health: float, keep_some: bool) -> int:
        """The most units, up to `qty`, whose wear `health` covers.

        The plant takes a job whose wear is at most the machine's health. With
        `keep_some`, the wear must also be less than the health, so the job
        never wears the machine out (a machine at 0 health is broken).
        """
        while qty > 0 and (self.wear(qty) > health or (keep_some and self.wear(qty) >= health)):
            qty -= 1
        return qty


@dataclass(frozen=True)
class _Job:
    """What a rule does on one machine this tick: whether it repairs it first, and the units."""

    repair: bool
    qty: int

    def actions(
        self, order_id: str, machine: _Machine, product: str, config: PlantConfig
    ) -> list[Action]:
        """The repair and the start, naming the product and the machine if the plant has several.

        On a plant with several machines the order id also names the machine, as
        a product's units may start on more than one in a tick.
        """
        where = {} if len(config.machines) == 1 else {"machine": machine.config.name}
        what = {} if len(config.products) == 1 else {"product": product}
        actions = [Action("repair_machine", where)] if self.repair else []
        if self.qty > 0:
            order_id += f"-{machine.config.name}" if where else ""
            start = {"order_id": order_id, "qty": self.qty, **what, **where}
            actions.append(Action("start_job", start))
        return actions

    def cost(self, machine: _Machine, unit_cost: float) -> float:
        repair = machine.config.repair_cost if self.repair else 0
        return repair + self.qty * unit_cost

    def describe(self, machine: _Machine, product: str) -> str:
        name = machine.config.name
        repaired = f"repaired {name}, then " if self.repair else ""
        if self.qty == 0:
            return f"{repaired}started nothing on {name}"
        return f"{repaired}started {self.qty} {product} on {name}"

    def after(self, machine: _Machine, product: str) -> MachineView:
        """The machine as this job of `product` leaves it: repaired if it was, worn by the
        units, fuller, and last used for `product` if any unit started."""
        view = machine.view
        health = FULL_HEALTH if self.repair else view.health
        return replace(
            view,
            health=round(health - machine.wear(self.qty), 1),
            in_production=view.in_production + self.qty,
            broken=view.broken and not self.repair,
            current_product=product if self.qty > 0 else view.current_product,
        )


def _units(cash: float, unit_cost: float) -> int:
    """Whole units `cash` pays for."""
    return max(0, math.floor(cash / unit_cost))


def _plan(machine: _Machine, qty: int, unit_cost: float, cash: float, careful: bool) -> _Job:
    """Whether to repair the machine first, and how many of `qty` units to start on it.

    A machine that has broken down is repaired whenever the cash pays for the
    repair, since its jobs are paused until then. Otherwise it is repaired
    first when it is worn out (0 health) or its health can't cover the job's
    wear, provided the cash then still pays for at least one unit. The job is
    then cut to what the cash pays for and to the wear the machine's health
    covers, so the plant takes it.

    `careful` is match_forecast's way: job spending never takes the cash below
    the repair cost, which stays in reserve, and a job may not wear the machine
    out. Otherwise (max_production) no cash is kept back, and a job may use the
    machine's last health point.
    """
    reserve = machine.config.repair_cost if careful else 0
    after_repair = cash - machine.config.repair_cost - reserve
    if machine.view.broken:
        if cash < machine.config.repair_cost:
            return _Job(False, 0)
        return _Job(True, _after_repair(machine, qty, unit_cost, after_repair, careful))
    if qty <= 0:
        return _Job(False, 0)
    health = machine.view.health
    worn_out = health <= 0  # the plant starts no job on it
    worn = worn_out or machine.covered(qty, health, careful) < qty
    if worn and after_repair >= unit_cost:
        return _Job(True, _after_repair(machine, qty, unit_cost, after_repair, careful))
    if worn_out:
        return _Job(False, 0)
    return _Job(
        False, min(machine.covered(qty, health, careful), _units(cash - reserve, unit_cost))
    )


def _after_repair(machine: _Machine, qty: int, unit_cost: float, cash: float, careful: bool) -> int:
    """The units of `qty` to start on the machine once it is repaired, with `cash` left."""
    return min(machine.covered(qty, FULL_HEALTH, careful), _units(cash, unit_cost))


def _fill(
    machines: list[_Machine], qty: int | None, unit_cost: float, cash: float, careful: bool
) -> list[_Job]:
    """The job on each of `machines`, in turn, for `qty` units in all.

    Each machine takes what is left of `qty`, as far as it has room, and as
    `_plan` cuts it; with `qty` None, each takes as many units as it has room
    for. Every machine gets a job, even with nothing left to start, so a
    machine that has broken down is repaired.
    """
    jobs: list[_Job] = []
    for machine in machines:
        left = machine.free if qty is None else qty - sum(job.qty for job in jobs)
        job = _plan(machine, min(left, machine.free), unit_cost, cash, careful)
        cash -= job.cost(machine, unit_cost)
        jobs.append(job)
    return jobs


def _machines_for(
    machines: dict[str, MachineView], shift: str, config: PlantConfig, product: str
) -> list[_Machine]:
    """The machines that make `product`, as `machines` has them now, in the order a rule fills
    them: those that start it with no changeover first, then those that make fewer products,
    then in the config's order."""
    makers = [
        _Machine(machine, machines[machine.name], shift)
        for machine in config.machines
        if product in machine.products
    ]
    if not makers:
        raise ValueError(f"No machine in config {config.name!r} makes {product!r}.")
    return sorted(makers, key=lambda m: (m.changes_over(product), len(m.config.products)))


def _described(machines: list[_Machine], jobs: list[_Job], product: str) -> str:
    """What the jobs do, in words: each that repairs or starts something, or else that nothing
    started on the first machine."""
    doing = [(m, job) for m, job in zip(machines, jobs, strict=True) if job.repair or job.qty > 0]
    return ", ".join(job.describe(m, product) for m, job in doing or [(machines[0], jobs[0])])


class Idle:
    """Never acts.

    The plant still pays its running cost every tick and sells nothing, so
    over n ticks it loses exactly n times the running cost: the floor any
    controller should beat.
    """

    name = "idle"

    def decide(self, snapshot: Snapshot, forecast: Forecast, config: PlantConfig) -> Decision:
        return Decision((), "Idle: no action.")


class _ProductByProduct:
    """A rule that decides each product in turn, on the machines that make it.

    The cash a product's jobs spend is no longer there for the next product,
    and the next product on the same machines sees them as the jobs leave them.
    """

    name: str

    def decide(self, snapshot: Snapshot, forecast: Forecast, config: PlantConfig) -> Decision:
        actions: list[Action] = []
        notes: list[str] = []
        cash = snapshot.cash
        views = {view.name: view for view in snapshot.machines}
        for product in config.products:
            machines = _machines_for(views, snapshot.shift, config, product.name)
            jobs, note = self._jobs(snapshot, forecast, product, machines, cash)
            order_id = f"{self.name}-{snapshot.tick}-{product.name}"
            for machine, job in zip(machines, jobs, strict=True):
                actions += job.actions(order_id, machine, product.name, config)
                cash -= job.cost(machine, product.unit_cost)
                views[machine.config.name] = job.after(machine, product.name)
            notes.append(note)
        return Decision(tuple(actions), " ".join(notes))

    def _jobs(
        self,
        snapshot: Snapshot,
        forecast: Forecast,
        product: ProductConfig,
        machines: list[_Machine],
        cash: float,
    ) -> tuple[list[_Job], str]:
        """The job on each of `machines` for `product`, in their order, and a note on them."""
        raise NotImplementedError


class MaxProduction(_ProductByProduct):
    """Each tick, fills each machine: as many units as its free capacity and the cash allow.

    A full load is the units that would fill the machine now: its capacity
    less the units in production on it. A machine that makes several
    products is filled with the first product planned that can start on it
    with no changeover (see the module's docstring), so it keeps making what
    it made first. When the machine is worn out, or its health can't cover
    the wear of a full load (the plant refuses a job that wears a machine by
    more than its health), it is repaired first, provided the cash then still
    pays for a unit. A machine that has broken down is repaired whenever the
    cash pays for it, even when it is full. The job is cut to what the cash
    pays for and, if the machine wasn't repaired, to the wear its health
    covers. It keeps no cash in reserve and ignores demand, so unsold stock
    piles up.
    """

    name = "max_production"

    def _jobs(
        self,
        snapshot: Snapshot,
        forecast: Forecast,
        product: ProductConfig,
        machines: list[_Machine],
        cash: float,
    ) -> tuple[list[_Job], str]:
        jobs = _fill(machines, None, product.unit_cost, cash, careful=False)
        return jobs, " ".join(
            _room(machine, job, product.name) for machine, job in zip(machines, jobs, strict=True)
        )


def _room(machine: _Machine, job: _Job, product: str) -> str:
    """max_production's note on a machine: full, or its room and the job on it."""
    if machine.free == 0 and not machine.view.broken:
        return f"{machine.config.name} is full."
    return f"{machine.config.name} has room for {machine.free}: {job.describe(machine, product)}."


class MatchForecast(_ProductByProduct):
    """Each tick, starts what the forecast says will sell when the units are ready.

    Readiness: a job started at tick T (the snapshot's tick) finishes, and
    its units go into stock and first sell, at tick R = T + the product's
    job duration, the tick the plant's clock moves to on the job's last tick.
    So the rule looks at the forecast for R.

    Surplus for R: the units that will be in stock at R before any job started
    now, projected from the stock now and the jobs in production (a job with
    k ticks left finishes at T + k). Each tick from T + 1 to R - 1 adds the
    jobs that finish then and sells the forecast demand of that tick as far
    as the stock goes (demand the stock can't meet is lost, not carried
    over); the jobs that finish at R are added last.

    The rule starts the forecast demand for R less that surplus, if positive,
    so never more than the forecast demand for R, on the machines that make
    the product, in the order the module's docstring gives, each up to its
    free capacity. Units started on a machine that changes over are ready
    its changeover time after R; the rule doesn't plan for that. On each
    machine, job spending never takes the cash below the machine's repair
    cost, which it keeps in reserve. If the machine is worn out or the job
    would wear it out (wear at least its health), the rule repairs it first,
    provided the cash then still pays for the reserve and a unit; otherwise
    it cuts the job to the wear the health covers with some left. A machine
    that has broken down is repaired whenever the cash pays for the repair,
    even with nothing to start. With no forecast for R (a horizon shorter
    than the job), it starts nothing.
    """

    name = "match_forecast"

    def _jobs(
        self,
        snapshot: Snapshot,
        forecast: Forecast,
        product: ProductConfig,
        machines: list[_Machine],
        cash: float,
    ) -> tuple[list[_Job], str]:
        ready = snapshot.tick + product.job_duration
        point = forecast.get(ready, {}).get(product.name)
        if point is None:
            jobs = _fill(machines, 0, product.unit_cost, cash, careful=True)
            repaired = "".join(
                f" Repaired {machine.config.name}."
                for machine, job in zip(machines, jobs, strict=True)
                if job.repair
            )
            return jobs, f"No forecast of {product.name} for tick {ready}.{repaired}"
        surplus = _surplus(snapshot, forecast, product.name, ready)
        wanted = max(0, point.demand - surplus)
        jobs = _fill(machines, wanted, product.unit_cost, cash, careful=True)
        note = (
            f"Tick {ready}: forecast {point.demand} {product.name}, {surplus} already covered, "
            f"{wanted} wanted: "
        )
        return jobs, note + _described(machines, jobs, product.name) + "."


def _surplus(snapshot: Snapshot, forecast: Forecast, product: str, ready: int) -> int:
    """Units of `product` in stock at tick `ready` before any job started now.

    See `MatchForecast` for how it is projected.
    """
    finishing: dict[int, int] = {}
    for job in snapshot.jobs:
        if job.product == product:
            tick = snapshot.tick + job.ticks_left
            finishing[tick] = finishing.get(tick, 0) + job.qty
    stock = snapshot.stock.get(product, 0)
    for tick in range(snapshot.tick + 1, ready):
        stock += finishing.get(tick, 0)
        point = forecast.get(tick, {}).get(product)
        stock -= min(stock, point.demand if point else 0)
    return stock + finishing.get(ready, 0)


# The benchmark rules by name.
POLICIES: dict[str, Policy] = {
    policy.name: policy for policy in (Idle(), MaxProduction(), MatchForecast())
}
