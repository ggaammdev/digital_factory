"""The text of the tools' answers: what Claude reads of the plant, and what its changes did.

`agent/tools.py` calls the functions here with the plant's `State`, and each
writes a short plain text for the model. `agent/operator_answers.py` has the
texts that only the operator in the chat reads. None of the answers grows with
the number of SKUs:

- every list is cut (`cut`) at `OVERVIEW_ROWS` in the overview and
  `LOOKUP_ROWS` in a lookup, and then says how many more there are and how to
  narrow the search;
- every answer stays under `RESULT_LIMIT` characters (`fitted`, `capped`): one
  that would pass it is written again with shorter lists.

What the answers say, beyond the plant's own numbers:

- Late and at risk are `plant/summary.py`'s: an order is late when its due
  tick has passed, and at risk when it isn't late yet and is expected to
  finish after its due tick.
- What an order loses is the money its lateness costs from now on if nothing
  changes: the family's `late_penalty` of its worth for each tick it is late
  when it finishes, or all of its worth when that is more than `cancel_after`
  ticks, less what it would lose if it finished now. It isn't given for an
  order with no expected finish: the overview says how many are in held jobs.
  The orders that lose the most come first.
- A SKU made to stock is short, or below cover, when it has less in stock than
  the planner's cover target for it. Once the planner has planned the tick,
  each such SKU has a job, so the overview finds them among the queued jobs,
  without a pass over the SKUs. After a cover is raised some have none until
  the next plan: `get_family` counts those too, in one pass over its SKUs.
- What a short SKU loses is the sales expected after its stock runs out and
  before its first job finishes, at their price less their materials, which
  are never bought for a unit that isn't made. While that job is held there is
  no finish: the answers give what each tick without stock loses.
- A position counts the jobs waiting in a machine's queue after the running
  one, held jobs included, as `move_job` does: 0 is next to start.
- A job a person placed (`policies/locks.py`) is marked as locked wherever its
  place is given. During Claude's review no job is.
- What a change does (`job_effect`, `repair_effect`, `cover_effect`) is read
  from the plant's state before and after it. The losses are compared over the
  orders and SKUs with an expected finish in both, so a hold doesn't look like
  a gain because the orders it stops have none. The changeovers are those the
  queues need as they stand, held jobs left out.
"""

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from digital_factory.plant.config import (
    FamilyConfig,
    MachineConfig,
    PlantConfig,
    dollars,
    names,
    plain_number,
    plural,
    sku_name,
)
from digital_factory.plant.interface import JobView, MachineView, OrderView, Snapshot
from digital_factory.plant.summary import is_at_risk, is_late, queued_ticks, summarize
from digital_factory.policies.base import Forecast, Plan, PlannerSettings
from digital_factory.policies.locks import Lock
from digital_factory.policies.planners import (
    MIN_STOCK_TARGET,
    jobs_for_stock,
    run_out_tick,
    stock_demand,
    stock_job_size,
)

# Where the lists in an answer are cut: each of the overview's, and a lookup's.
OVERVIEW_ROWS = 15
LOOKUP_ROWS = 25
# Every answer is shorter than this many characters.
RESULT_LIMIT = 6_000
# The orders a job's line names; it counts the others.
ORDERS_PER_JOB = 3
# The orders or SKUs named, of those whose loss a change moves the most; it counts the others.
LOSSES_NAMED = 3

# What `find_orders` can filter by: all open orders, or one of these.
ORDER_STATUSES = ("open", "late", "at_risk", "rush", "held", "unassigned")

# The most ticks of cover `set_stock_cover` takes.
MAX_STOCK_COVER = 48


# --- The size of an answer ---


def cut(rows: Sequence[str], most: int, narrow: str) -> list[str]:
    """A list's lines, at most `most` of them; when there are more, a last line says how many,
    and `narrow` how to narrow the search."""
    lines = [f"- {row}" for row in rows[:most]]
    if len(rows) > most:
        lines.append(f"- ... and {len(rows) - most} more: {narrow}")
    return lines


def fitted(write: Callable[[int], str], rows: int) -> str:
    """An answer under `RESULT_LIMIT` characters: `write` gives its text with every list cut at
    a number of rows, `rows` at first and then fewer until it fits. The lists say how many they
    leave out; an answer that is too long without them is `capped`."""
    text = write(rows)
    while len(text) >= RESULT_LIMIT and rows > 1:
        rows = rows * 2 // 3
        text = write(rows)
    return capped(text)


def capped(text: str) -> str:
    """The text, or when it reaches `RESULT_LIMIT` characters, its first lines and a last one
    that says it was cut."""
    if len(text) < RESULT_LIMIT:
        return text
    notice = f"\n(Cut here: the whole answer has {len(text)} characters. Ask for less.)"
    kept = text[: RESULT_LIMIT - 1 - len(notice)]
    return (kept[: kept.rfind("\n")] if "\n" in kept else kept) + notice


# --- The state an answer is written from ---


@dataclass(frozen=True)
class _Shortage:
    """A stock SKU with less in stock than its cover target, and its job that finishes first."""

    job: JobView
    out: bool  # whether it has no stock at all
    per_tick: float  # $ of sales, less their materials, that a tick without stock loses
    # $ lost between the stock's end and the job's; for a held job, over the forecast's
    # ticks, which only ranks it among the others.
    loses: float

    @property
    def held(self) -> bool:
        """Whether no job of the SKU has an expected finish: every one of them is held."""
        return self.job.expected_finish is None


@dataclass(frozen=True)
class State:
    """The plant's state when a tool is called, and what the answers look up in it, each worked
    out in one pass over the orders or jobs."""

    snapshot: Snapshot
    forecast: Forecast
    settings: PlannerSettings
    config: PlantConfig

    @cached_property
    def queues(self) -> dict[str, list[JobView]]:
        """Each machine's jobs in queue order, the running one first."""
        queues: dict[str, list[JobView]] = {m.name: [] for m in self.snapshot.machines}
        for job in self.snapshot.jobs:
            queues[job.machine].append(job)
        return queues

    @cached_property
    def positions(self) -> dict[str, int | None]:
        """Each job's position among the jobs waiting on its machine; None when it is running."""
        positions: dict[str, int | None] = {}
        for jobs in self.queues.values():
            waiting = [job for job in jobs if job.state != "running"]
            positions |= {job.id: None for job in jobs if job.state == "running"}
            positions |= {job.id: position for position, job in enumerate(waiting)}
        return positions

    @cached_property
    def jobs(self) -> dict[str, JobView]:
        return {job.id: job for job in self.snapshot.jobs}

    @cached_property
    def orders(self) -> dict[str, OrderView]:
        return {order.id: order for order in self.snapshot.orders}

    @cached_property
    def locks(self) -> dict[str, Lock]:
        """The locks a person set, by job."""
        return {lock.job: lock for lock in self.settings.locks}

    @cached_property
    def urgent_first(self) -> list[OrderView]:
        """The open orders, those that lose the most first, then by due tick."""
        return sorted(self.snapshot.orders, key=lambda order: (-self.loses(order), order.due_at))

    @cached_property
    def work(self) -> dict[str, int]:
        """Each machine's ticks of queued work."""
        return queued_ticks(self.snapshot)

    @cached_property
    def changeovers(self) -> dict[str, int]:
        """The waiting jobs that change their machine over, by id, with the units of output it
        takes: jobs of another family than the last one before them that isn't held."""
        ticks = {machine.name: machine.changeover_ticks for machine in self.config.machines}
        found = {}
        for machine in self.snapshot.machines:
            family = machine.last_family
            for job in self.queues[machine.name]:
                if job.state == "held":
                    continue
                if job.state == "queued" and family not in (None, job.family):
                    found[job.id] = ticks[machine.name] * machine.rate
                family = job.family
        return found

    @cached_property
    def demand(self) -> dict[str, float]:
        """Each stock family's expected units ordered per tick."""
        return stock_demand(self.forecast, self.config)

    def expected(self, sku: str) -> float:
        """The units of a SKU made to stock expected to be ordered a tick."""
        return self.demand[self.config.family_of(sku).name] * self.config.sku_share(sku)

    def is_short(self, sku: str) -> bool:
        """Whether a SKU made to stock has less in stock than its cover target."""
        target = self.cover(self.config.family_of(sku).name) * self.expected(sku)
        return stock_job_size(target, self.snapshot.stock.get(sku, 0), lot=1) > 0

    def sales_per_tick(self, sku: str) -> float:
        """What a tick without stock of a SKU made to stock loses, in $: the price of the units
        expected to be ordered, less their materials."""
        family = self.config.family_of(sku)
        return self.expected(sku) * (family.price - family.unit_cost)

    @cached_property
    def shortages(self) -> dict[str, list[_Shortage]]:
        """The SKUs below their cover target, by stock family, those that lose the most first."""
        first: dict[str, JobView] = {}  # SKU -> its job that finishes first
        for job in self.snapshot.jobs:
            if job.family in self.demand:
                first[job.sku] = min(first.get(job.sku, job), job, key=_finish)
        found: dict[str, list[_Shortage]] = {}
        for job in first.values():
            shortage = self._shortage(job)
            if shortage is not None:
                found.setdefault(job.family, []).append(shortage)
        return {
            family: sorted(shortages, key=lambda shortage: -shortage.loses)
            for family, shortages in found.items()
        }

    def _shortage(self, job: JobView) -> _Shortage | None:
        """How the SKU of a job for stock is short of its cover target; None when it isn't."""
        if not self.is_short(job.sku):
            return None
        out_at = run_out_tick(self.snapshot, job.sku, self.expected(job.sku))
        until = job.expected_finish
        if until is None:
            until = self.snapshot.tick + len(self.forecast)
        ticks = 0 if out_at is None else max(0, until - out_at)
        per_tick = self.sales_per_tick(job.sku)
        return _Shortage(job, not self.snapshot.stock.get(job.sku), per_tick, ticks * per_tick)

    @cached_property
    def order_losses(self) -> dict[str, float]:
        """What each open order with an expected finish loses, by id."""
        return {
            order.id: self.loses(order)
            for order in self.snapshot.orders
            if order.expected_finish is not None
        }

    @cached_property
    def stock_losses(self) -> dict[str, float]:
        """What each SKU below its cover target loses, by SKU, when a job of it has an expected
        finish."""
        return {
            shortage.job.sku: shortage.loses
            for shortages in self.shortages.values()
            for shortage in shortages
            if not shortage.held
        }

    def machine(self, name: str) -> MachineView:
        """The view of a machine of the plant."""
        return next(machine for machine in self.snapshot.machines if machine.name == name)

    def cover(self, family: str) -> int:
        """The stock cover in force for a stock family, in ticks."""
        return self.settings.stock_cover.get(family, 0)

    def loses(self, order: OrderView) -> float:
        """What an order's lateness costs from now on if nothing changes, in $ (see the
        module's docstring)."""
        if order.expected_finish is None:
            return 0.0
        family = self.config.family(order.family)
        already = _late_share(family, self.snapshot.tick - order.due_at)
        return _worth(order) * (_late_share(family, order.expected_finish - order.due_at) - already)

    def place(self, job: JobView) -> str:
        """Where a job is: its machine and its position in the queue."""
        position = self.positions[job.id]
        where = "running" if position is None else f"pos {position}"
        return f"{job.machine} {where}{self.marks(job)}"

    def marks(self, job: JobView) -> str:
        """What a person did to a job, to follow its place: ' held', ' locked', ' held and
        locked' or ''."""
        marks = (("held", job.state == "held"), ("locked", job.id in self.locks))
        found = " and ".join(mark for mark, yes in marks if yes)
        return f" {found}" if found else ""


def _finish(job: JobView) -> float:
    """A job's expected finish, for comparing: never, for a held job."""
    return math.inf if job.expected_finish is None else job.expected_finish


def _late_share(family: FamilyConfig, late: int) -> float:
    """The share of its worth that an order of the family loses when it ships `late` ticks after
    its due tick: all of it once it is cancelled."""
    if late <= 0:
        return 0.0
    if family.cancel_after is not None and late > family.cancel_after:
        return 1.0
    return min(1.0, (family.late_penalty or 0.0) * late)


def _worth(order: OrderView) -> float:
    """What an order pays when it ships on time, in $."""
    return order.qty * order.price


def _job_worth(state: State, job: JobView) -> float:
    """What a job's orders pay when they ship on time, in $."""
    return sum(_worth(state.orders[order]) for order in job.orders)


def _whole_dollars(amount: float) -> str:
    return dollars(round(amount))


# --- Orders and jobs, a line each ---


def _order_row(state: State, order: OrderView, new: frozenset[str] = frozenset()) -> str:
    """An open order's line; `new` holds the orders the planner scheduled this tick."""
    parts = [
        f"{order.id} {order.sku} x{order.qty} {_whole_dollars(_worth(order))}",
        f"due {order.due_at}",
    ]
    if order.expected_finish is not None:
        parts.append(f"finish {order.expected_finish}")
    loses = round(state.loses(order))
    if loses:
        parts.append(f"loses {dollars(loses)}")
    parts.append(
        "in no job" if order.job is None else f"{order.job} {state.place(state.jobs[order.job])}"
    )
    parts += [word for word, yes in (("rush", order.rush), ("new", order.id in new)) if yes]
    return ", ".join(parts)


def _job_details(state: State, job: JobView) -> list[str]:
    """What a job makes, for which orders or stock, when it is due and expected to finish."""
    return job_facts(state, job) + _prospects(state, job)


def job_facts(state: State, job: JobView) -> list[str]:
    """What a job makes, for which orders and by when, or for stock."""
    parts = [f"{job.sku} x{job.qty}"]
    if job.orders:
        return [*parts, _orders_of(job), f"due {job.due_at}"]
    if job.family in state.demand:
        return [*parts, _stock_left(state, job.sku)]
    return [*parts, "for stock"]


def _prospects(state: State, job: JobView) -> list[str]:
    """When a job is expected to finish, and what its orders lose by then: the parts there are."""
    parts = [] if job.expected_finish is None else [f"finish {job.expected_finish}"]
    loses = round(sum(state.loses(state.orders[order]) for order in job.orders))
    return [*parts, f"loses {dollars(loses)}"] if loses else parts


def _orders_of(job: JobView) -> str:
    """The orders a job is made for: the first few by id, and how many more."""
    named = " ".join(job.orders[:ORDERS_PER_JOB])
    more = len(job.orders) - ORDERS_PER_JOB
    return f"for {named}{f' and {more} more' if more > 0 else ''}"


def _stock_left(state: State, sku: str) -> str:
    """What a job for stock is for: what is left of its SKU, and until when that lasts."""
    left = state.snapshot.stock.get(sku, 0)
    if not left:
        return "for stock (none left)"
    out_at = run_out_tick(state.snapshot, sku, state.expected(sku))
    lasts = "" if out_at is None else f", lasts to {out_at}"
    return f"for stock ({left} left{lasts})"


def job_row(state: State, job: JobView) -> str:
    """A job's line in a list of jobs of several machines."""
    return ", ".join([f"{job.id} {state.place(job)}", *_job_details(state, job)])


# --- get_overview ---


def overview_text(state: State, plan: Plan | None, rows: int, more: Sequence[str] = ()) -> str:
    """The overview, with the lines `more` after the totals."""
    summary = summarize(state.snapshot, state.forecast, state.config)
    lines = [*_totals(state, summary["totals"]), *more]
    lines += ["", "Machine groups (for each machine: ticks of queued work, health):"]
    lines += _group_lines(state, summary["groups"])
    lines += ["", f"The planner this tick: {_planned(state, plan)}"]
    lines += [*_changed_covers(state, rows), ""]
    lines += _exceptions(state, _scheduled(plan), rows)
    return "\n".join(lines)


def _totals(state: State, totals: dict[str, Any]) -> list[str]:
    snapshot = state.snapshot
    running = sum(job.state == "running" for job in snapshot.jobs)
    lines = [
        f"Tick {snapshot.tick}. Cash {_whole_dollars(snapshot.cash)}. "
        f"{plural(totals['units_in_stock'], 'unit')} in stock.",
        f"Open orders: {totals['open_orders']}, of them {totals['late_orders']} late, "
        f"{totals['at_risk_orders']} at risk, {totals['rush_orders']} rush, "
        f"{totals['unassigned_orders']} in no job. If nothing changes, lateness costs "
        f"{_whole_dollars(sum(map(state.loses, snapshot.orders)))} from now on."
        f"{_not_counted(state)}",
        f"Jobs: {running} running, {totals['jobs_queued']} queued, {totals['jobs_held']} held. "
        f"Machines: {len(snapshot.machines)}, {totals['machines_broken']} broken.",
    ]
    last = snapshot.last_tick
    if last:
        lines.append(
            f"Last tick: {plural(last.get('orders_shipped', 0), 'order')} shipped "
            f"({last.get('orders_shipped_late', 0)} late), {last.get('orders_cancelled', 0)} "
            f"cancelled, {plural(last.get('units_lost', 0), 'unit')} lost for want of stock."
        )
    return lines


def _not_counted(state: State) -> str:
    """The orders in held jobs, which have no expected finish and so no loss; '' for none."""
    held = [job for job in state.snapshot.jobs if job.state == "held" and job.orders]
    if not held:
        return ""
    orders = sum(len(job.orders) for job in held)
    worth = _whole_dollars(sum(_job_worth(state, job) for job in held))
    return f" Not counted: {plural(orders, 'order')} worth {worth} in held jobs."


def _group_lines(state: State, groups: dict[str, Any]) -> list[str]:
    """A line per machine group, with each of its machines."""
    config = state.config
    at_risk = Counter(
        config.family(order.family).group
        for order in state.snapshot.orders
        if is_at_risk(order, state.snapshot.tick)
    )
    machines: dict[str, list[str]] = {name: [] for name in groups}
    for machine in state.snapshot.machines:
        machines[machine.group].append(_machine_load(state, machine))
    return [
        f"- {name}: {plural(group['machines'], 'machine')}, {group['machines_broken']} broken; "
        f"orders {group['open_orders']} open, {group['late_orders']} late, {at_risk[name]} at "
        f"risk; mean {plural(group['queued_work_ticks'], 'tick')} of work: "
        f"{', '.join(machines[name])}"
        for name, group in groups.items()
    ]


def _machine_load(state: State, machine: MachineView) -> str:
    """A machine's ticks of queued work and health, in short: 'M01 8 (40%)'."""
    broken = " BROKEN" if machine.broken else ""
    return f"{machine.name} {state.work[machine.name]} ({round(machine.health)}%{broken})"


def _scheduled(plan: Plan | None) -> frozenset[str]:
    """The orders the planner put in a job this tick."""
    actions = plan.actions if plan is not None else ()
    return frozenset(
        order
        for action in actions
        if action.kind == "queue_job"
        for order in action.args.get("orders", ())
    )


def _planned(state: State, plan: Plan | None) -> str:
    """What the planner did this tick: its note, its new jobs counted by machine group, and how
    many of the orders it scheduled won't be on time. Never its actions one by one."""
    if plan is None:
        return "not known."
    group_of = {machine.name: machine.group for machine in state.snapshot.machines}
    jobs = Counter(group_of[a.args["machine"]] for a in plan.actions if a.kind == "queue_job")
    if not jobs:
        return plan.note
    counts = ", ".join(f"{g.name} {jobs[g.name]}" for g in state.config.groups if jobs[g.name])
    tick, new = state.snapshot.tick, _scheduled(plan)
    behind = sum(
        order.id in new and (is_late(order, tick) or is_at_risk(order, tick))
        for order in state.snapshot.orders
    )
    return (
        f"{plan.note} New jobs by group: {counts}. Late or at risk among the orders it "
        f"scheduled: {f'{behind} (marked new below)' if behind else 'none'}."
    )


def _changed_covers(state: State, rows: int) -> list[str]:
    """A line on the stock covers a review changed from the plant's own setting, cut at `rows`
    families; none when there are none."""
    changed = [
        f"{family.name} {state.cover(family.name)} (own {family.stock_cover})"
        for family in state.config.families
        if family.kind == "stock" and state.cover(family.name) != family.stock_cover
    ]
    if not changed:
        return []
    more = len(changed) - rows
    rest = f" ... and {more} more: get_family shows a family's cover" if more > 0 else ""
    return [
        "Stock covers you changed from the plant's own, in ticks, still in force: "
        f"{', '.join(changed[:rows])}{rest}."
    ]


def _exceptions(state: State, new: frozenset[str], rows: int) -> list[str]:
    """What needs attention, a list each, cut at `rows`; the lists with nothing are named in
    one last line."""
    tick, orders = state.snapshot.tick, state.urgent_first
    late = [order for order in orders if is_late(order, tick)]
    at_risk = [order for order in orders if is_at_risk(order, tick)]
    listed = {order.id for order in late + at_risk}
    rush = [order for order in orders if order.rush and order.id not in listed]
    search = "find_orders with status {} and a family, SKU or machine finds them."
    broken = [m for m in state.snapshot.machines if m.broken and state.queues[m.name]]
    broken.sort(key=lambda m: -sum(_job_worth(state, job) for job in state.queues[m.name]))
    held = [job for job in state.snapshot.jobs if job.state == "held"]
    held.sort(key=lambda job: -_job_worth(state, job))
    lists = (
        ("Late orders", _order_rows(state, late, new), search.format("late")),
        ("Orders at risk", _order_rows(state, at_risk, new), search.format("at_risk")),
        ("Broken machines with queued work", _broken_rows(state, broken), "marked BROKEN above."),
        (
            "Held jobs (their orders have no expected finish)",
            [_held_row(state, job) for job in held],
            "their orders are worth no more than these; get_machine marks a machine's held jobs.",
        ),
        ("Other rush orders", _order_rows(state, rush, new), search.format("rush")),
        (
            "Stock families with jobs for SKUs below cover ('loses': sales, less materials)",
            _stock_rows(state),
            "they lose no more than these; get_family shows one.",
        ),
    )
    lines = []
    for title, found, narrow in lists:
        if found:
            lines += [f"{title}: {len(found)}", *cut(found, rows, narrow)]
    nothing = [title.partition(" (")[0] for title, found, _ in lists if not found]
    if nothing:
        lines.append(f"None at present: {', '.join(t[0].lower() + t[1:] for t in nothing)}.")
    return lines


def _order_rows(state: State, orders: Iterable[OrderView], new: frozenset[str]) -> list[str]:
    return [_order_row(state, order, new) for order in orders]


def _broken_rows(state: State, machines: Iterable[MachineView]) -> list[str]:
    """A line per broken machine with queued work: what waits for it, and what a repair costs."""
    costs = {machine.name: machine.repair_cost for machine in state.config.machines}
    rows = []
    for machine in machines:
        jobs = state.queues[machine.name]
        dues = [job.due_at for job in jobs if job.due_at is not None]
        orders = sum(len(job.orders) for job in jobs)
        due = f", the first due {min(dues)}" if dues else ""
        rows.append(
            f"{machine.name} ({machine.group}): {plural(len(jobs), 'job')} for "
            f"{plural(orders, 'order')}{due}; a repair costs {dollars(costs[machine.name])}"
        )
    return rows


def _held_row(state: State, job: JobView) -> str:
    """A held job's line, with what its orders are worth."""
    worth = f", worth {_whole_dollars(_job_worth(state, job))}" if job.orders else ""
    return f"{job_row(state, job)}{worth}"


def _stock_rows(state: State) -> list[str]:
    """A line per stock family with a job for a SKU below cover, with the job of its SKU that
    loses the most; the families that lose the most first."""

    def loses(family: str) -> float:
        return sum(shortage.loses for shortage in state.shortages[family])

    return [
        f"{family} ({state.config.family(family).group}): "
        f"{_shortage_losses(state.shortages[family])}; "
        f"worst {job_row(state, state.shortages[family][0].job)}"
        for family in sorted(state.shortages, key=lambda family: -loses(family))
    ]


def _shortage_losses(shortages: Sequence[_Shortage]) -> str:
    """How many of a stock family's SKUs are short and what they lose: until their jobs finish,
    and for those whose job is held, each tick without stock."""
    text = _short_counts(len(shortages), sum(shortage.out for shortage in shortages))
    held = [shortage for shortage in shortages if shortage.held]
    if len(held) < len(shortages):
        lost = sum(shortage.loses for shortage in shortages if not shortage.held)
        text += f", loses about {_whole_dollars(lost)}"
    if held:
        a_tick = _whole_dollars(sum(shortage.per_tick for shortage in held))
        whose = "its job is held" if len(shortages) == 1 else f"the job of {len(held)} is held"
        text += f"; {whose}, which loses about {a_tick} a tick once out of stock"
    return text


def _short_counts(short: int, out: int) -> str:
    return f"{plural(short, 'SKU')} short, {out} with no stock"


# --- find_orders ---


@dataclass(frozen=True)
class Search:
    """What `find_orders` is asked for: a status, and names (empty or None: any)."""

    status: str
    family: str | None
    sku: str | None
    machine: str | None
    order: str | None = None  # one order's id, which only the operator can ask for

    def problem(self, config: PlantConfig) -> str | None:
        """What is wrong with the search, in words, or None."""
        if self.status not in ORDER_STATUSES:
            return f"No status is named {self.status!r}: use {names(ORDER_STATUSES)}."
        if self.family and named(config.families, self.family) is None:
            return no_family(config, self.family)
        if self.sku and not config.has_sku(self.sku):
            return no_sku(config, self.sku)
        if self.machine and named(config.machines, self.machine) is None:
            return no_machine(config, self.machine)
        return None

    def matches(self, state: State, order: OrderView) -> bool:
        job = None if order.job is None else state.jobs[order.job]
        return (
            _has_status(order, job, self.status, state.snapshot.tick)
            and (not self.family or order.family == self.family)
            and (not self.sku or order.sku == self.sku)
            and (not self.machine or (job is not None and job.machine == self.machine))
            and (not self.order or order.id == self.order)
        )

    def words(self) -> str:
        """The search in words: 'status late, family F001'."""
        filters = (
            ("family", self.family),
            ("SKU", self.sku),
            ("machine", self.machine),
            ("order", self.order),
        )
        return ", ".join([f"status {self.status}", *(f"{k} {v}" for k, v in filters if v)])

    def narrower(self) -> str:
        """How to narrow the search: the filters it doesn't use yet."""
        unused = [] if self.status != "open" else ["status"]
        filters = (("family", self.family), ("sku", self.sku), ("machine", self.machine))
        unused += [name for name, value in filters if not value]
        return (
            f"add a filter: {' or '.join(unused)}." if unused else "they lose no more than these."
        )


def _has_status(order: OrderView, job: JobView | None, status: str, tick: int) -> bool:
    return {
        "open": True,
        "late": is_late(order, tick),
        "at_risk": is_at_risk(order, tick),
        "rush": order.rush,
        "held": job is not None and job.state == "held",
        "unassigned": job is None,
    }[status]


def orders_text(state: State, search: Search, rows: int) -> str:
    problem = search.problem(state.config)
    if problem is not None:
        return problem
    found = [order for order in state.urgent_first if search.matches(state, order)]
    if not found:
        return f"No open order matches: {search.words()}.{_why_none(state.config, search)}"
    lines = [
        f"Tick {state.snapshot.tick}. {plural(len(found), 'open order')} ({search.words()}), "
        "those that lose the most first, then by due tick:"
    ]
    return "\n".join(lines + cut(_order_rows(state, found, frozenset()), rows, search.narrower()))


def _why_none(config: PlantConfig, search: Search) -> str:
    """Why no order matches a search in a stock family, or for one order; '' for another."""
    name = config.family_of(search.sku).name if search.sku else search.family
    if name and config.family(name).kind == "stock":
        return (
            f" {name} is made to stock: its orders are filled from stock when they arrive, so "
            f"none stays open. get_family shows its stock."
        )
    if search.order:
        return " An order that shipped or was cancelled isn't open any more."
    return ""


# --- get_machine ---


def machine_text(state: State, name: str, rows: int) -> str:
    config = named(state.config.machines, name)
    if config is None:
        return no_machine(state.config, name)
    view = state.machine(name)
    jobs = state.queues[name]
    lines = [
        f"Tick {state.snapshot.tick}. {_machine_facts(config, view)}",
        f"{plural(state.work[name], 'tick')} of queued work. {_others(state, view)}",
    ]
    if not jobs:
        return "\n".join([*lines, "Its queue is empty."])
    lines.append(
        f"Its queue: {plural(len(jobs), 'job')}, in order, each with its position for move_job:"
    )
    narrow = f"find_orders with machine {name} and a status finds orders in any of them."
    return "\n".join(lines + cut(_queue_rows(state, view), rows, narrow))


def _machine_facts(config: MachineConfig, view: MachineView) -> str:
    """What a machine is and how it is doing, in a line."""
    broken = "BROKEN: it makes nothing until repaired; " if view.broken else ""
    return (
        f"{view.name} ({view.group}): {broken}{_health(config, view)}; a repair costs "
        f"{dollars(config.repair_cost)}. {plural(view.rate, 'unit')} a tick, changeover "
        f"{plural(config.changeover_ticks, 'tick')}, last family {view.last_family or 'none'}."
    )


def _health(config: MachineConfig, view: MachineView) -> str:
    """A machine's health, and when it may break down: its chance a tick at that health."""
    health = f"health {round(view.health)}%"
    if view.broken or not config.breakdown.possible:
        return health
    chance = config.breakdown.chance(view.health)
    at_risk = f", {round(100 * chance, 1)}% a tick at this health" if chance else ""
    below = plain_number(config.breakdown.below_health)
    return f"{health} (below {below} it may break down{at_risk})"


def _others(state: State, view: MachineView) -> str:
    """The queued work of the other machines of the group, which a job could move to."""
    others = [
        _machine_load(state, machine)
        for machine in state.snapshot.machines
        if machine.group == view.group and machine.name != view.name
    ]
    if not others:
        return f"It is the only machine of {view.group}."
    return f"The others of {view.group}, with their health: {', '.join(others)}."


def _queue_rows(state: State, view: MachineView) -> list[str]:
    """A line per job of a machine, in queue order, that says where it changes over."""
    rows = []
    for job in state.queues[view.name]:
        position = state.positions[job.id]
        if position is None:
            place = "paused" if view.broken else "running"
        else:
            place = f"pos {position}"
        parts = [f"{place}{state.marks(job)}: {job.id}", *_job_details(state, job)]
        if job.id in state.changeovers:
            parts.append("changeover")
        rows.append(", ".join(parts))
    return rows


# --- get_family ---


def family_text(state: State, name: str, rows: int) -> str:
    family = named(state.config.families, name)
    if family is None:
        return no_family(state.config, name)
    summary = summarize(state.snapshot, state.forecast, state.config)["families"][name]
    lines = [
        f"Tick {state.snapshot.tick}. {name}: made to {family.kind}, group {family.group}, "
        f"{plural(family.skus, 'SKU')}; price {dollars(family.price)}, materials "
        f"{dollars(family.unit_cost)} a unit.",
        f"{plural(summary['units_in_stock'], 'unit')} in stock. Forecast: about "
        f"{plural(summary['expected_units'], 'unit')} ordered over the next "
        f"{plural(len(state.forecast), 'tick')}.",
    ]
    lines += _cover_lines(state, family) if family.kind == "stock" else _open(state, family)
    jobs = sorted((job for job in state.snapshot.jobs if job.family == name), key=_finish)
    if not jobs:
        return "\n".join([*lines, "No job in the queues."])
    lines.append(f"Its jobs: {len(jobs)}, by expected finish:")
    narrow = "they finish later; get_machine shows a machine's whole queue."
    return "\n".join(lines + cut([job_row(state, job) for job in jobs], rows, narrow))


def _open(state: State, family: FamilyConfig) -> list[str]:
    """The open orders of a family made to order, counted."""
    tick = state.snapshot.tick
    orders = [order for order in state.snapshot.orders if order.family == family.name]
    late = sum(is_late(order, tick) for order in orders)
    at_risk = sum(is_at_risk(order, tick) for order in orders)
    return [
        f"Open orders: {len(orders)}, of them {late} late, {at_risk} at risk, "
        f"{sum(order.rush for order in orders)} rush."
    ]


def _cover_lines(state: State, family: FamilyConfig) -> list[str]:
    """A stock family's cover: which SKUs the planner stocks at it, and which are short now."""
    cover = state.cover(family.name)
    return [
        f"Cover: {plural(cover, 'tick')} of expected demand (the plant's own setting is "
        f"{family.stock_cover}). When a SKU's stock and jobs fall below that, the planner "
        f"queues a job for it. {stocked(state, family)} {_lot(state, family)}",
        f"Below cover now: {_short_now(state, family)}. Its orders are filled from stock when "
        "they arrive and what is missing is lost, so none stays open.",
    ]


def _short_now(state: State, family: FamilyConfig) -> str:
    """How many of a stock family's SKUs are below cover, those with no job yet included, as
    after a cover is raised."""
    short = short_skus(state, family)
    counts = _short_counts(len(short), sum(sku not in state.snapshot.stock for sku in short))
    waiting = without_job(state, short)
    if waiting and state.locks:
        left = "too little cash is left after the locked jobs' materials"
        return f"{counts}, {waiting} with no job ({left})"
    return f"{counts}, {waiting} with no job until the next plan" if waiting else counts


def short_skus(state: State, family: FamilyConfig) -> list[str]:
    """A stock family's SKUs below cover: one pass over its SKUs."""
    return [sku for sku in state.config.skus(family.name) if state.is_short(sku)]


def without_job(state: State, short: Iterable[str]) -> int:
    """How many of a family's SKUs below cover have no job. While jobs are locked, the planner
    leaves out the jobs for stock that the cash left after their materials doesn't cover."""
    in_jobs = {job.sku for job in state.snapshot.jobs}
    return sum(sku not in in_jobs for sku in short)


def stocked(state: State, family: FamilyConfig) -> str:
    """How many of a stock family's SKUs the planner stocks at the cover in force, from what
    cover on it stocks the others, and the sales lost until then."""
    cover, more, lost = state.cover(family.name), [], 0.0
    for count, expected in _tiers(state, family):
        if count and expected > 0 and not stock_job_size(cover * expected, 0, lot=1):
            needed = math.ceil(MIN_STOCK_TARGET / expected)
            above = f" (at most {MAX_STOCK_COVER} is allowed)" if needed > MAX_STOCK_COVER else ""
            more.append(f"; {count} more from a cover of about {plural(needed, 'tick')}{above}")
            lost += count * expected
    text = (
        f"At this cover it stocks {skus_stocked(state, family)} of the "
        f"{plural(family.skus, 'SKU')}, the best sellers first{''.join(more)}."
    )
    if not more:
        return text
    return (
        f"{text} Those it doesn't stock are expected to be ordered {_rate(lost)} a tick in all: "
        "sales that are lost once any stock left of them is gone."
    )


def _lot(state: State, family: FamilyConfig) -> str:
    """How long the least the planner makes of a SKU at once lasts, for a stock family's best
    sellers and for its other SKUs."""
    lasts = [
        f"{_ticks_lasting(family.qty[1] / expected)} for {which}"
        for (count, expected), which in zip(
            _tiers(state, family), ("a best seller", "another SKU"), strict=True
        )
        if count and expected > 0
    ]
    if not lasts:
        return "No orders of it are expected."
    return (
        f"A job makes at least {plural(family.qty[1], 'unit')} of a SKU, which at the expected "
        f"demand last about {' and '.join(lasts)}."
    )


def _ticks_lasting(ticks: float) -> str:
    """A length of time in ticks, to a tenth under 10 ticks: '3.1 ticks', '83 ticks'."""
    return plural(round(ticks, 1) if ticks < 10 else round(ticks), "tick")


def _rate(units: float) -> str:
    """A number of units a tick in words, to two digits when it is under 1."""
    return plural(float(f"{units:.2g}") if units < 1 else round(units, 1), "unit")


def skus_stocked(state: State, family: FamilyConfig) -> int:
    """How many of a stock family's SKUs have a cover target worth a job for stock."""
    cover = state.cover(family.name)
    return sum(
        count
        for count, expected in _tiers(state, family)
        if stock_job_size(cover * expected, 0, lot=1)
    )


def _tiers(state: State, family: FamilyConfig) -> list[tuple[int, float]]:
    """A stock family's best sellers and its other SKUs: how many, and the units each of them is
    expected to be ordered a tick. A family's SKUs have at most these two shares of its orders,
    so one SKU of each stands for all of them."""
    return [
        (count, state.expected(sku_name(family.name, index)))
        for count, index in ((family.top_skus, 1), (family.skus - family.top_skus, family.skus))
    ]


# --- What a change did ---


def job_effect(before: State, after: State, name: str) -> str:
    """What moving, holding or releasing a job did: where it is and when it finishes, now and
    before, what a hold keeps waiting, and how the changeovers and losses changed."""
    was, now = before.jobs[name], after.jobs[name]
    lines = [
        f"{job_row(after, now)}. Before: "
        f"{', '.join([before.place(was), *_prospects(before, was)])}."
    ]
    if now.expected_finish is not None and after.machine(now.machine).broken:
        lines[0] += f" {now.machine} is BROKEN: the finish counts it as repaired now."
    held = now.state == "held" and was.state != "held"
    if held:
        lines += _kept_waiting(after, now)
    lines.append(_changeover_effect(before, after, "While held it" if held else "It"))
    # A job that is held only before or only after has no finish to compare.
    apart = (was.expected_finish is None) != (now.expected_finish is None)
    lines.append(_losses(before, after, "The other jobs: lateness" if apart else "Lateness"))
    return "\n".join(lines)


def _kept_waiting(state: State, job: JobView) -> list[str]:
    """What a job just held keeps waiting: its orders, and when the first is cancelled, or the
    stock of its SKU."""
    family = state.config.family(job.family)
    if family.kind == "stock":
        return [
            f"Until release_job the planner counts its {plural(job.qty, 'unit')} as coming and "
            f"queues that much less of {job.sku}.{_without_it(state, job.sku)}"
        ]
    if job.due_at is None or family.cancel_after is None:
        return []
    worth = _whole_dollars(_job_worth(state, job))
    one = len(job.orders) == 1
    return [
        f"Until release_job its {'order' if one else f'{len(job.orders)} orders'}, worth {worth}, "
        f"can't ship; {'it' if one else 'the first'} is cancelled if still open at the end of "
        f"tick {job.due_at + family.cancel_after}."
    ]


def _without_it(state: State, sku: str) -> str:
    """What a tick without stock of a SKU loses while its jobs are held; '' when another job
    of it will finish."""
    others = (job for job in state.snapshot.jobs if job.sku == sku)
    if any(job.expected_finish is not None for job in others):
        return ""
    out_at = run_out_tick(state.snapshot, sku, state.expected(sku))
    if out_at is None:
        return ""
    left = state.snapshot.stock.get(sku, 0)
    lasts = f"The {left} left last to tick {out_at}" if left else "None is left"
    a_tick = _whole_dollars(state.sales_per_tick(sku))
    return f" {lasts}: each tick without stock loses about {a_tick} of sales, less materials."


def _changeover_effect(before: State, after: State, change: str) -> str:
    """The changeovers a change adds to the queues or saves, and the output they take; `change`
    is the first words."""
    count = len(after.changeovers) - len(before.changeovers)
    if not count:
        return f"{change} adds no changeover."
    # Machines of different rates can make the two differ in sign: the units then stay out.
    units = sum(after.changeovers.values()) - sum(before.changeovers.values())
    output = f", {plural(abs(units), 'unit')} of output" if units * count > 0 else ""
    does = "adds" if count > 0 else "saves"
    return f"{change} {does} {plural(abs(count), 'changeover')}{output}."


def _losses(before: State, after: State, lateness: str) -> str:
    """How a change moved what lateness costs, and running out of stock if it moved that;
    `lateness` is the first words."""
    text = _compared(f"{lateness} costs", before.order_losses, after.order_losses)
    was, now = before.stock_losses, after.stock_losses
    if _moved(was, now):
        text += f". Lost stock sales, less materials, {_compared('cost about', was, now)}"
    return f"{text}."


def _compared(what: str, before: Mapping[str, float], after: Mapping[str, float]) -> str:
    """A loss after a change against before it, over the orders or SKUs in both: in all, and for
    those it moved the most."""
    both = [name for name in before if name in after]
    change = sum(after[name] - before[name] for name in both)
    than = "than" if round(change) else "as"
    text = (
        f"{what} {_whole_dollars(sum(after[name] for name in both))} from now on, "
        f"{_difference(change)} {than} before"
    )
    moved = _moved(before, after)
    if not moved:
        return text
    most = [f"{name} {_difference(after[name] - before[name])}" for name in moved[:LOSSES_NAMED]]
    others = len(moved) - LOSSES_NAMED
    return f"{text} ({', '.join(most)}{f' and {plural(others, "other")}' if others > 0 else ''})"


def _moved(before: Mapping[str, float], after: Mapping[str, float]) -> list[str]:
    """The orders or SKUs in both whose loss changed by a dollar or so, the largest change
    first."""
    moved = [name for name in before if name in after and round(after[name] - before[name])]
    return sorted(moved, key=lambda name: -abs(after[name] - before[name]))


def _difference(change: float) -> str:
    """A change in a loss, in words: '$320 less', '$80 more' or 'the same'."""
    if not round(change):
        return "the same"
    return f"{_whole_dollars(abs(change))} {'less' if change < 0 else 'more'}"


def repair_effect(before: State, after: State, name: str) -> str:
    """What a repair did: the machine as it was, the jobs that go on, and the cash left."""
    config, was = named(before.config.machines, name), before.machine(name)
    jobs = plural(len(after.queues[name]), "job")
    if was.broken:
        state = f"It was broken; the finishes shown counted it as repaired. Its queue: {jobs}"
    else:
        state = f"It was working, at {_health(config, was)}. Its queue: {jobs}"
    return f"{state}. Cash left: {_whole_dollars(after.snapshot.cash)}."


def cover_effect(before: State, after: State, name: str) -> str:
    """What a new stock cover does: how many of the family's SKUs the planner stocks at it, and
    the jobs it would queue for them if it planned now."""
    family = after.config.family(name)
    lines = [
        f"{stocked(after, family)} At the cover before, it stocked "
        f"{skus_stocked(before, family)}. "
        f"{_lot(after, family)}",
        "It takes effect in the planner's next plan, at the next tick. With the stock and jobs "
        f"there are now, that plan would queue {_stock_plan(after, family)}.",
    ]
    queued = sum(job.family == name and job.state == "queued" for job in after.snapshot.jobs)
    if queued and after.cover(name) < before.cover(name):
        lines.append(f"What is queued for it now stays ({plural(queued, 'job')}).")
    return "\n".join(lines)


def _stock_plan(state: State, family: FamilyConfig) -> str:
    """The jobs for a stock family's SKUs that the planner would queue at the cover in force:
    one pass over the family's SKUs."""
    only = PlannerSettings({family.name: state.cover(family.name)})
    jobs = jobs_for_stock(state.snapshot, state.forecast, only, state.config)
    if not jobs:
        return f"no job for {family.name}"
    units = sum(job.qty for job in jobs)
    rates = [machine.rate for machine in state.config.machines_of(family.group)]
    ticks = math.ceil(units * len(rates) / sum(rates))
    return (
        f"about {plural(len(jobs), 'job')} for {family.name}: {plural(units, 'unit')}, "
        f"{_whole_dollars(units * family.unit_cost)} of materials, {plural(ticks, 'tick')} of "
        "one machine's work before changeovers"
    )


# --- Names Claude gets wrong ---


def named(items: Sequence[Any], name: str) -> Any:
    """The machine or family config called `name`, or None."""
    return next((item for item in items if item.name == name), None)


def no_machine(config: PlantConfig, name: str) -> str:
    return (
        f"No machine is named {name!r}. The machines are {names(m.name for m in config.machines)}."
    )


def no_family(config: PlantConfig, name: str) -> str:
    first, last = config.families[0].name, config.families[-1].name
    return f"No family is named {name!r}. The plant has {len(config.families)}: {first} to {last}."


def no_sku(config: PlantConfig, sku: str) -> str:
    family = named(config.families, sku.rpartition("-")[0])
    if family is None:
        example = sku_name(config.families[0].name, 1)
        return f"No SKU is named {sku!r}. A SKU is named by its family and number: {example}."
    first, last = sku_name(family.name, 1), sku_name(family.name, family.skus)
    return f"No SKU is named {sku!r}. The SKUs of {family.name} are {first} to {last}."
