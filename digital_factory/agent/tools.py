"""What Claude reads of the plant: an overview, and lookups of orders, a machine and a family.

`PlantTools` is Claude's only access to the plant, through the `Plant`
interface. Its answers are short plain text written for the model, and none
of them grows with the number of SKUs:

- every list is cut (`cut`) at `OVERVIEW_ROWS` in the overview and
  `LOOKUP_ROWS` in a lookup, and then says how many more there are and how to
  narrow the search;
- every answer stays under `RESULT_LIMIT` characters (`fitted`): one that
  would pass it is written again with shorter lists.

What the answers say, beyond the plant's own numbers:

- Late and at risk are `plant/summary.py`'s: an order is late when its due
  tick has passed, and at risk when it isn't late yet and is expected to
  finish after its due tick.
- What an order loses is the money its lateness costs from now on if nothing
  changes: the family's `late_penalty` of its worth for each tick it is late
  when it finishes, or all of its worth when that is more than `cancel_after`
  ticks, less what it would lose if it finished now. It isn't given for an
  order with no expected finish. The orders that lose the most come first.
- A stock family is below cover when some of its SKUs have less in stock than
  the planner's cover target for them. Once it has planned the tick, each such
  SKU has a job, so they are found among the queued jobs, without a pass over
  the family's SKUs. What such a SKU loses is the price of the units expected
  to be ordered after its stock runs out and before its first job finishes.
- A position counts the jobs waiting in a machine's queue after the running
  one, held jobs included, as `move_job` does: 0 is next to start.
"""

import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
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
from digital_factory.plant.interface import JobView, MachineView, OrderView, Plant, Snapshot
from digital_factory.plant.summary import is_at_risk, is_late, queued_ticks, summarize
from digital_factory.policies.base import Forecast, Plan, PlannerSettings
from digital_factory.policies.planners import (
    MIN_STOCK_TARGET,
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

# What `find_orders` can filter by: all open orders, or one of these.
ORDER_STATUSES = ("open", "late", "at_risk", "rush", "held", "unassigned")


@dataclass
class TurnActivity:
    """What Claude saw and did in one turn, for the decision log.

    `snapshot` is the plant's state when the turn began, after the planner's
    actions, and `state` its summary (`plant/summary.py`). `plan` is what the
    planner did this tick (None when not known), `reads` the read tools called,
    in order, and `actions` each change with what became of it, as
    `decision_log.action_entry` gives it.
    """

    snapshot: Snapshot
    state: dict[str, Any]
    plan: Plan | None = None
    reads: list[str] = field(default_factory=list)
    actions: list[dict[str, Any]] = field(default_factory=list)


class PlantTools:
    """The tools Claude is given: its only access to the plant, through the `Plant` interface.

    The read tools are the state feed: `get_overview`, `find_orders`,
    `get_machine` and `get_family`. Each reads the plant as it is when called,
    so it shows the changes made earlier in the turn.

    `descriptions` holds the description Claude reads for each tool
    (`tool_descriptions`), each method's docstring describes its arguments to
    Claude, and `functions` gives the methods by tool name. `settings` are the
    planner's settings in force. `turn` collects what the current turn read and
    did, for the decision log; `begin_turn` starts a new one.
    """

    def __init__(self, plant: Plant, settings: PlannerSettings) -> None:
        self.plant = plant
        self.settings = settings
        self.descriptions = tool_descriptions(plant.config)
        self.begin_turn()

    def begin_turn(self, plan: Plan | None = None) -> None:
        """Start collecting a new turn from the plant's state now, after the planner carried
        out its `plan` for the tick."""
        snapshot = self.plant.snapshot()
        state = summarize(snapshot, self.plant.forecast(), self.plant.config)
        self.turn = TurnActivity(snapshot, state, plan)

    def functions(self) -> dict[str, Callable[..., str]]:
        """The tool functions Claude is given, by tool name, in order."""
        return {
            "get_overview": self.get_overview,
            "find_orders": self.find_orders,
            "get_machine": self.get_machine,
            "get_family": self.get_family,
        }

    def _read(self, tool: str, write: "Callable[[_State, int], str]", rows: int) -> str:
        """A read tool's answer, within the size limit: `write` gives its text from the plant's
        state now, with its lists cut at a number of rows, at most `rows`."""
        self.turn.reads.append(tool)
        plant = self.plant
        state = _State(plant.snapshot(), plant.forecast(), self.settings, plant.config)
        return fitted(lambda most: write(state, most), rows)

    def get_overview(self) -> str:
        """The plant's state in short, and what needs attention."""
        plan = self.turn.plan
        return self._read(
            "get_overview", lambda state, rows: _overview(state, plan, rows), OVERVIEW_ROWS
        )

    def find_orders(
        self,
        status: str | None = None,
        family: str | None = None,
        sku: str | None = None,
        machine: str | None = None,
    ) -> str:
        """
        Finds open orders.

        Args:
            status: One of open, late, at_risk, rush, held and unassigned. Left out: open.
            family: Only orders of this product family, such as F001.
            sku: Only orders of this SKU, such as F001-002.
            machine: Only orders whose job is in this machine's queue, such as M01.
        """
        words = (status or "open").strip().lower().replace(" ", "_")  # "At risk" as at_risk
        search = _Search(words, family, sku, machine)
        return self._read(
            "find_orders", lambda state, rows: _orders_found(state, search, rows), LOOKUP_ROWS
        )

    def get_machine(self, machine: str) -> str:
        """
        Shows one machine and its queue.

        Args:
            machine: The machine's name, such as M01.
        """
        return self._read(
            "get_machine", lambda state, rows: _machine(state, machine, rows), LOOKUP_ROWS
        )

    def get_family(self, family: str) -> str:
        """
        Shows one product family and its jobs.

        Args:
            family: The family's name, such as F001.
        """
        return self._read(
            "get_family", lambda state, rows: _family(state, family, rows), LOOKUP_ROWS
        )


def tool_descriptions(config: PlantConfig) -> dict[str, str]:
    """The description Claude reads for each tool, by name.

    They give the plant's totals and its machine groups, and never list its
    families or SKUs, so they are as long for a large catalog as for a small one.
    """
    plant = (
        f"{plural(len(config.machines), 'machine')} in "
        f"{plural(len(config.groups), 'machine group')} "
        f"({names(group.name for group in config.groups)})"
    )
    return {
        "get_overview": (
            "Returns the plant's state in short and what needs attention; read it first. It "
            "gives the tick, cash, orders and jobs in all, what the last tick brought, a line "
            f"for each machine group with the ticks of queued work and the health of its "
            f"machines (the plant has {plant}), and what the planner did this tick. Then the "
            f"exceptions, the most costly first and at most {OVERVIEW_ROWS} of each: late "
            "orders, orders at risk, broken machines with queued work, held jobs, other rush "
            "orders, and stock families below cover. An order's line gives its units (x) and "
            "worth, its due tick and expected finish, its job, and the job's machine and "
            "position in the queue (pos 0 is next after the running job). 'loses' is the money "
            "that waiting until the expected finish still costs if nothing changes."
        ),
        "find_orders": (
            f"Returns the open orders that match every filter given, at most {LOOKUP_ROWS}, the "
            "most costly first, each with its job, machine and position. The filters: status is "
            "open (all of them), late (due tick passed), at_risk (expected to finish after the "
            "due tick), rush, held (its job is held) or unassigned (in no job); family, sku and "
            "machine are names. Only made-to-order families have open orders."
        ),
        "get_machine": (
            f"Returns one of the plant's {plural(len(config.machines), 'machine')}: whether it "
            "works, its health, rate, changeover time and repair cost, the queued work of the "
            "other machines of its group, and its queue in order. Each job's line has its "
            "position (0 is next after the running job; move_job uses the same numbers), SKU, "
            "units, orders, due tick, expected finish, and whether it needs a changeover. At "
            f"most {LOOKUP_ROWS} jobs."
        ),
        "get_family": (
            f"Returns one of the plant's {len(config.families)} product families: made to stock "
            "or to order, its machine group, price, stock, forecast for the next "
            f"{plural(config.forecast_horizon, 'tick')}, its late and other open orders, and "
            f"its jobs with their machines and positions, at most {LOOKUP_ROWS}. For a family "
            "made to stock, also its cover (the ticks of expected demand the planner keeps in "
            "stock) and which of its SKUs that is enough to stock."
        ),
    }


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
    loses: float  # $ of orders expected between the stock's end and the job's


@dataclass(frozen=True)
class _State:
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
    def urgent_first(self) -> list[OrderView]:
        """The open orders, those that lose the most first, then by due tick."""
        return sorted(self.snapshot.orders, key=lambda order: (-self.loses(order), order.due_at))

    @cached_property
    def work(self) -> dict[str, int]:
        """Each machine's ticks of queued work."""
        return queued_ticks(self.snapshot)

    @cached_property
    def demand(self) -> dict[str, float]:
        """Each stock family's expected units ordered per tick."""
        return stock_demand(self.forecast, self.config)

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
        family = self.config.family(job.family)
        demand = self.demand[job.family] * self.config.sku_share(job.sku)
        stock = self.snapshot.stock.get(job.sku, 0)
        target = self.cover(job.family) * demand
        if not stock_job_size(target, stock, lot=1):
            return None
        out_at = run_out_tick(self.snapshot, job.sku, demand)
        ticks = 0
        if out_at is not None and job.expected_finish is not None:
            ticks = max(0, job.expected_finish - out_at)
        return _Shortage(job, stock == 0, demand * ticks * family.price)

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
        if position is None:
            return f"{job.machine} running"
        return f"{job.machine} pos {position}{' held' if job.state == 'held' else ''}"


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


def _whole_dollars(amount: float) -> str:
    return dollars(round(amount))


# --- Orders and jobs, a line each ---


def _order_row(state: _State, order: OrderView, new: frozenset[str] = frozenset()) -> str:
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


def _job_details(state: _State, job: JobView) -> list[str]:
    """What a job makes, for which orders or stock, when it is due and expected to finish."""
    parts = [f"{job.sku} x{job.qty}"]
    if job.orders:
        parts += [_orders_of(job), f"due {job.due_at}"]
    elif job.family in state.demand:
        parts.append(_stock_left(state, job.sku))
    else:
        parts.append("for stock")
    if job.expected_finish is not None:
        parts.append(f"finish {job.expected_finish}")
    loses = round(sum(state.loses(state.orders[order]) for order in job.orders))
    if loses:
        parts.append(f"loses {dollars(loses)}")
    return parts


def _orders_of(job: JobView) -> str:
    """The orders a job is made for: the first few by id, and how many more."""
    named = " ".join(job.orders[:ORDERS_PER_JOB])
    more = len(job.orders) - ORDERS_PER_JOB
    return f"for {named}{f' and {more} more' if more > 0 else ''}"


def _stock_left(state: _State, sku: str) -> str:
    """What a job for stock is for: what is left of its SKU, and until when that lasts."""
    left = state.snapshot.stock.get(sku, 0)
    if not left:
        return "for stock (none left)"
    family = state.config.family_of(sku).name
    out_at = run_out_tick(state.snapshot, sku, state.demand[family] * state.config.sku_share(sku))
    lasts = "" if out_at is None else f", lasts to {out_at}"
    return f"for stock ({left} left{lasts})"


def _job_row(state: _State, job: JobView) -> str:
    """A job's line in a list of jobs of several machines."""
    return ", ".join([f"{job.id} {state.place(job)}", *_job_details(state, job)])


# --- get_overview ---


def _overview(state: _State, plan: Plan | None, rows: int) -> str:
    summary = summarize(state.snapshot, state.forecast, state.config)
    lines = _totals(state, summary["totals"])
    lines += ["", "Machine groups (for each machine: ticks of queued work, health):"]
    lines += _group_lines(state, summary["groups"])
    lines += ["", f"The planner this tick: {_planned(state, plan)}", ""]
    lines += _exceptions(state, _scheduled(plan), rows)
    return "\n".join(lines)


def _totals(state: _State, totals: dict[str, Any]) -> list[str]:
    snapshot = state.snapshot
    running = sum(job.state == "running" for job in snapshot.jobs)
    lines = [
        f"Tick {snapshot.tick}. Cash {_whole_dollars(snapshot.cash)}. "
        f"{plural(totals['units_in_stock'], 'unit')} in stock.",
        f"Open orders: {totals['open_orders']}, of them {totals['late_orders']} late, "
        f"{totals['at_risk_orders']} at risk, {totals['rush_orders']} rush, "
        f"{totals['unassigned_orders']} in no job. If nothing changes, lateness costs "
        f"{_whole_dollars(sum(map(state.loses, snapshot.orders)))} from now on.",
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


def _group_lines(state: _State, groups: dict[str, Any]) -> list[str]:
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


def _machine_load(state: _State, machine: MachineView) -> str:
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


def _planned(state: _State, plan: Plan | None) -> str:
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


def _exceptions(state: _State, new: frozenset[str], rows: int) -> list[str]:
    """What needs attention, a list each, cut at `rows`; the lists with nothing are named in
    one last line."""
    tick, orders = state.snapshot.tick, state.urgent_first
    late = [order for order in orders if is_late(order, tick)]
    at_risk = [order for order in orders if is_at_risk(order, tick)]
    listed = {order.id for order in late + at_risk}
    rush = [order for order in orders if order.rush and order.id not in listed]
    search = "find_orders with status {} and a family, SKU or machine finds them."
    broken = [m for m in state.snapshot.machines if m.broken and state.queues[m.name]]
    held = [job for job in state.snapshot.jobs if job.state == "held"]
    lists = (
        ("Late orders", _order_rows(state, late, new), search.format("late")),
        ("Orders at risk", _order_rows(state, at_risk, new), search.format("at_risk")),
        ("Broken machines with queued work", _broken_rows(state, broken), "marked BROKEN above."),
        (
            "Held jobs (their orders have no expected finish)",
            [_job_row(state, job) for job in held],
            search.format("held"),
        ),
        ("Other rush orders", _order_rows(state, rush, new), search.format("rush")),
        (
            "Stock families below cover",
            _stock_rows(state),
            "they lose no more than these; get_family shows one.",
        ),
    )
    lines = []
    for title, found, narrow in lists:
        if found:
            lines += [f"{title}: {len(found)}", *cut(found, rows, narrow)]
    nothing = [title.partition(" (")[0].lower() for title, found, _ in lists if not found]
    if nothing:
        lines.append(f"None at present: {', '.join(nothing)}.")
    return lines


def _order_rows(state: _State, orders: Iterable[OrderView], new: frozenset[str]) -> list[str]:
    return [_order_row(state, order, new) for order in orders]


def _broken_rows(state: _State, machines: Iterable[MachineView]) -> list[str]:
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


def _stock_rows(state: _State) -> list[str]:
    """A line per stock family below cover, with the job of its SKU that loses the most; the
    families that lose the most first."""

    def loses(family: str) -> float:
        return sum(shortage.loses for shortage in state.shortages[family])

    return [
        f"{family} ({state.config.family(family).group}): "
        f"{_shortage_counts(state.shortages[family])}, loses about "
        f"{_whole_dollars(loses(family))}; worst {_job_row(state, state.shortages[family][0].job)}"
        for family in sorted(state.shortages, key=lambda family: -loses(family))
    ]


def _shortage_counts(shortages: Sequence[_Shortage]) -> str:
    out = sum(shortage.out for shortage in shortages)
    return f"{plural(len(shortages), 'SKU')} short, {out} with no stock"


# --- find_orders ---


@dataclass(frozen=True)
class _Search:
    """What `find_orders` is asked for: a status, and names (empty or None: any)."""

    status: str
    family: str | None
    sku: str | None
    machine: str | None

    def problem(self, config: PlantConfig) -> str | None:
        """What is wrong with the search, in words, or None."""
        if self.status not in ORDER_STATUSES:
            return f"No status is named {self.status!r}: use {names(ORDER_STATUSES)}."
        if self.family and _named(config.families, self.family) is None:
            return _no_family(config, self.family)
        if self.sku and not config.has_sku(self.sku):
            return _no_sku(config, self.sku)
        if self.machine and _named(config.machines, self.machine) is None:
            return _no_machine(config, self.machine)
        return None

    def matches(self, state: _State, order: OrderView) -> bool:
        job = None if order.job is None else state.jobs[order.job]
        return (
            _has_status(order, job, self.status, state.snapshot.tick)
            and (not self.family or order.family == self.family)
            and (not self.sku or order.sku == self.sku)
            and (not self.machine or (job is not None and job.machine == self.machine))
        )

    def words(self) -> str:
        """The search in words: 'status late, family F001'."""
        filters = (("family", self.family), ("SKU", self.sku), ("machine", self.machine))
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


def _orders_found(state: _State, search: _Search, rows: int) -> str:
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


def _why_none(config: PlantConfig, search: _Search) -> str:
    """Why no order can match a search in a stock family; '' for another."""
    name = config.family_of(search.sku).name if search.sku else search.family
    if name and config.family(name).kind == "stock":
        return (
            f" {name} is made to stock: its orders are filled from stock when they arrive, so "
            f"none stays open. get_family shows its stock."
        )
    return ""


# --- get_machine ---


def _machine(state: _State, name: str, rows: int) -> str:
    config = _named(state.config.machines, name)
    if config is None:
        return _no_machine(state.config, name)
    view = next(machine for machine in state.snapshot.machines if machine.name == name)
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
    risk = ""
    if config.breakdown.possible and not view.broken:
        chance = config.breakdown.chance(view.health)
        below = f"below {plain_number(config.breakdown.below_health)} it may break down"
        risk = f" ({below}: now {round(100 * chance, 1)}% a tick)" if chance else f" ({below})"
    return (
        f"{view.name} ({view.group}): {broken}health {round(view.health)}%{risk}; a repair costs "
        f"{dollars(config.repair_cost)}. {plural(view.rate, 'unit')} a tick, changeover "
        f"{plural(config.changeover_ticks, 'tick')}, last family {view.last_family or 'none'}."
    )


def _others(state: _State, view: MachineView) -> str:
    """The queued work of the other machines of the group, which a job could move to."""
    others = [
        _machine_load(state, machine)
        for machine in state.snapshot.machines
        if machine.group == view.group and machine.name != view.name
    ]
    if not others:
        return f"It is the only machine of {view.group}."
    return f"The others of {view.group}, with their health: {', '.join(others)}."


def _queue_rows(state: _State, view: MachineView) -> list[str]:
    """A line per job of a machine, in queue order, that says where it changes over: to a job of
    another family than the last one before it that isn't held."""
    rows, before = [], None
    for job in state.queues[view.name]:
        position = state.positions[job.id]
        if position is None:
            place = "paused" if view.broken else "running"
        else:
            place = f"pos {position}{' held' if job.state == 'held' else ''}"
            before = before or view.last_family
        parts = [f"{place}: {job.id}", *_job_details(state, job)]
        if job.state != "held":
            if before not in (None, job.family):
                parts.append("changeover")
            before = job.family
        rows.append(", ".join(parts))
    return rows


# --- get_family ---


def _family(state: _State, name: str, rows: int) -> str:
    family = _named(state.config.families, name)
    if family is None:
        return _no_family(state.config, name)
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
    return "\n".join(lines + cut([_job_row(state, job) for job in jobs], rows, narrow))


def _open(state: _State, family: FamilyConfig) -> list[str]:
    """The open orders of a family made to order, counted."""
    tick = state.snapshot.tick
    orders = [order for order in state.snapshot.orders if order.family == family.name]
    late = sum(is_late(order, tick) for order in orders)
    at_risk = sum(is_at_risk(order, tick) for order in orders)
    return [
        f"Open orders: {len(orders)}, of them {late} late, {at_risk} at risk, "
        f"{sum(order.rush for order in orders)} rush."
    ]


def _cover_lines(state: _State, family: FamilyConfig) -> list[str]:
    """A stock family's cover: which SKUs the planner stocks at it, and which are short now."""
    cover = state.cover(family.name)
    shortages = state.shortages.get(family.name, [])
    return [
        f"Cover: {plural(cover, 'tick')} of expected demand (the plant's own setting is "
        f"{family.stock_cover}). When a SKU's stock and jobs fall below that, the planner "
        f"queues a job of at least {plural(family.qty[1], 'unit')}. {_stocked(state, family)}",
        f"Below cover now: {_shortage_counts(shortages)}. Its orders are filled from stock when "
        "they arrive and what is missing is lost, so none stays open.",
    ]


def _stocked(state: _State, family: FamilyConfig) -> str:
    """How many of a stock family's SKUs the planner stocks at the cover in force, and from
    what cover on it stocks the others.

    A family's SKUs have two shares of its orders at most, the best sellers'
    and the others', so two SKUs stand for all of them.
    """
    cover, demand = state.cover(family.name), state.demand[family.name]
    tiers = [(family.top_skus, 1), (family.skus - family.top_skus, family.skus)]
    stocked, more = 0, []
    for count, index in tiers:
        expected = demand * state.config.sku_share(sku_name(family.name, index))  # units a tick
        if stock_job_size(cover * expected, 0, lot=1):
            stocked += count
        elif count and expected > 0:
            needed = math.ceil(MIN_STOCK_TARGET / expected)
            more.append(f"; {count} more from a cover of about {plural(needed, 'tick')}")
    return (
        f"At this cover it stocks {stocked} of the {plural(family.skus, 'SKU')}, the best "
        f"sellers first{''.join(more)}."
    )


# --- Names Claude gets wrong ---


def _named(items: Sequence[Any], name: str) -> Any:
    """The machine or family config called `name`, or None."""
    return next((item for item in items if item.name == name), None)


def _no_machine(config: PlantConfig, name: str) -> str:
    return (
        f"No machine is named {name!r}. The machines are {names(m.name for m in config.machines)}."
    )


def _no_family(config: PlantConfig, name: str) -> str:
    first, last = config.families[0].name, config.families[-1].name
    return f"No family is named {name!r}. The plant has {len(config.families)}: {first} to {last}."


def _no_sku(config: PlantConfig, sku: str) -> str:
    family = _named(config.families, sku.rpartition("-")[0])
    if family is None:
        example = sku_name(config.families[0].name, 1)
        return f"No SKU is named {sku!r}. A SKU is named by its family and number: {example}."
    first, last = sku_name(family.name, 1), sku_name(family.name, family.skus)
    return f"No SKU is named {sku!r}. The SKUs of {family.name} are {first} to {last}."
