"""Operational metrics of a run, computed from its plant's SQLite file.

The measures that compare deciders on the order-driven plant: profit, revenue
and costs by kind; the orders placed, shipped, lost, cancelled and still open;
on-time delivery and lateness of the make-to-order orders; the fill rate of
the stock orders; how busy the machines were, the capacity they spent changing
over, the ticks they were broken and their repairs; the average stock; and,
from the decision log, the actions the plant refused and Claude's changes by
kind. They are given for the whole plant, per machine group and per machine.

In shadow mode the plant is the planner's, and so are its metrics: Claude's
changes there, accepted or refused, never reached the plant and aren't
counted. `evaluation/shadow.py` compares them.

They come from the history the plant wrote (`plant/history.py`) and from the
decision log in the same file (`decision_log.py`), added up by SQL, so a run's
metrics need only its file and take a fraction of a second on the large plant.

A run covers the ticks in the history's `ticks` table, up to `until_tick` if
given. Orders that arrived after its last tick (the plant writes the next
tick's arrivals with each tick) and decisions made after it are left out.

The file is only read: it is opened read-only, and a file of another schema
version is refused rather than backed up.
"""

import os
import sqlite3
from collections import defaultdict
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from digital_factory.plant.config import CHANGE_KINDS
from digital_factory.plant.history import SCHEMA_VERSION

LAST_TICK_QUERY = "SELECT MAX(tick) FROM ticks WHERE :until IS NULL OR tick <= :until"
# The plant's own totals: its money and stock come from these, so profit is the cash it made.
PLANT_QUERY = """
    SELECT COUNT(*) AS ticks, TOTAL(revenue) AS revenue, TOTAL(penalties) AS penalties,
           TOTAL(materials_cost) AS materials_cost, TOTAL(running_cost) AS running_cost,
           TOTAL(holding_cost) AS holding_cost, TOTAL(repair_cost) AS repair_cost,
           TOTAL(units_in_stock) AS stock_ticks
    FROM ticks WHERE tick <= :last
"""
CASH_QUERY = "SELECT cash FROM ticks WHERE tick = :last"
# Per machine, in the order the plant writes them (its config's).
MACHINES_QUERY = """
    SELECT machine AS name, machine_group AS machine_group, MAX(rate) AS rate,
           TOTAL(units_made) AS units_made, TOTAL(rate) AS capacity,
           TOTAL(changeover_units * 1.0 / rate) AS changeover_ticks,
           TOTAL(broken) AS downtime_ticks, TOTAL(broke_down) AS breakdowns,
           TOTAL(repairs) AS repairs, TOTAL(repair_cost) AS repair_cost
    FROM machine_ticks WHERE tick <= :last
    GROUP BY machine ORDER BY MIN(rowid)
"""
# Per machine group. An order's row holds its final state, so whether it had shipped or was
# cancelled by the last tick is read from the ticks it did so at, not from its status.
ORDERS_QUERY = """
    SELECT machine_group AS name,
           COUNT(*) AS orders_placed,
           TOTAL(shipped_at <= :last) AS orders_shipped,
           TOTAL(shipped_at <= :last AND shipped_at > due_at) AS orders_shipped_late,
           TOTAL(status = 'lost') AS orders_lost,
           TOTAL(cancelled_at <= :last) AS orders_cancelled,
           TOTAL(kind = 'order' AND due_at <= :last) AS orders_due,
           TOTAL(kind = 'order' AND due_at <= :last AND shipped_at <= due_at) AS orders_on_time,
           TOTAL(CASE WHEN shipped_at <= :last AND shipped_at > due_at
                      THEN shipped_at - due_at END) AS ticks_late,
           TOTAL(CASE WHEN kind = 'stock' THEN qty END) AS stock_units_ordered,
           TOTAL(CASE WHEN kind = 'stock' THEN units_filled END) AS stock_units_filled,
           TOTAL(CASE WHEN shipped_at <= :last THEN revenue END) AS revenue,
           TOTAL(CASE WHEN shipped_at <= :last THEN penalty END) AS penalties
    FROM orders WHERE placed_at <= :last
    GROUP BY machine_group
"""
JOBS_QUERY = """
    SELECT machine_group AS name, TOTAL(materials_cost) AS materials_cost
    FROM jobs WHERE started_at <= :last
    GROUP BY machine_group
"""
FAMILIES_QUERY = """
    SELECT machine_group AS name, TOTAL(holding_cost) AS holding_cost, TOTAL(stock) AS stock_ticks
    FROM family_ticks WHERE tick <= :last
    GROUP BY machine_group
"""
# The decision log's actions, one row per action. Every decider's refusals count, and Claude's
# changes when the plant performed them; neither in shadow mode, where no action reached it.
REFUSED_QUERY = """
    SELECT COUNT(*) FROM decisions, json_each(decisions.actions) AS action
    WHERE decisions.tick <= :last AND decisions.mode != 'shadow'
      AND json_extract(action.value, '$.ok') = 0
"""
CHANGES_QUERY = """
    SELECT json_extract(action.value, '$.kind'), COUNT(*)
    FROM decisions, json_each(decisions.actions) AS action
    WHERE decisions.tick <= :last AND decisions.who LIKE 'agent:%' AND decisions.mode != 'shadow'
      AND json_extract(action.value, '$.ok') = 1 AND json_extract(action.value, '$.applied') = 1
    GROUP BY 1
"""

MONEY = ("revenue", "penalties", "materials_cost", "holding_cost", "repair_cost")
COUNTS = (
    "orders_placed",
    "orders_shipped",
    "orders_shipped_late",
    "orders_lost",
    "orders_cancelled",
    "units_made",
    "downtime_ticks",
    "breakdowns",
    "repairs",
)
# What the plant's own totals give for the whole plant, in place of its groups' sums.
PLANT_TOTALS = (*MONEY, "stock_ticks")

type Sums = defaultdict[str, float]


@dataclass(frozen=True)
class MachineMetrics:
    """A machine's work over a run."""

    machine_group: str
    rate: int  # units it can make a tick
    units_made: int
    utilization_pct: float | None  # units made / (rate × ticks)
    changeover_ticks: float  # capacity spent changing over, in ticks of its rate
    downtime_ticks: int  # ticks it was broken through the work, so made nothing
    breakdowns: int
    repairs: int
    repair_cost: float


@dataclass(frozen=True)
class GroupMetrics:
    """The measures of a machine group over a run; `Metrics` holds them for the whole plant.

    Money is in dollars and percentages run from 0 to 100. A ratio with
    nothing to divide by is None. A group's orders are those of its families,
    its costs those of its families and machines; the running cost is the
    plant's alone, so a group's profit leaves it out.
    """

    profit: float  # revenue less penalties and costs
    revenue: float  # the full price of what shipped
    penalties: float  # what late shipping took off the revenue
    materials_cost: float
    holding_cost: float
    repair_cost: float
    orders_placed: int
    orders_shipped: int  # a stock order with any unit filled counts as shipped
    orders_shipped_late: int
    orders_lost: int  # stock orders of which no unit was filled
    orders_cancelled: int
    orders_open: int  # still open after the last tick
    on_time_delivery_pct: float | None  # of made-to-order orders due in the run, shipped by due
    mean_lateness_ticks: float | None  # mean ticks late of the orders shipped late
    fill_rate_pct: float | None  # of stock orders' units, the share filled
    units_made: int
    utilization_pct: float | None  # units made / capacity (rate × ticks, summed over machines)
    changeover_ticks: float  # summed over machines, each in ticks of its rate
    downtime_ticks: int  # machine-ticks broken
    breakdowns: int
    repairs: int
    average_stock: float | None  # units in stock at a tick's end, on average


@dataclass(frozen=True)
class Metrics(GroupMetrics):
    """Operational metrics of a run: the plant's measures, then what only the plant has.

    `profit` counts the running cost and equals `final_cash` less
    `starting_cash`. `claude_changes` holds the changes Claude made, by kind
    (every kind listed, zero for a planner alone); `refused_actions` counts
    the actions the plant refused, whoever sent them. Neither counts what
    Claude did in shadow mode.
    """

    ticks: int
    starting_cash: float
    final_cash: float  # at the last tick's end, before the next tick's orders arrive
    running_cost: float
    refused_actions: int
    claude_changes: dict[str, int]
    groups: dict[str, GroupMetrics]
    machines: dict[str, MachineMetrics]

    def as_dict(self) -> dict[str, Any]:
        """The metrics as plain JSON values, the groups and machines nested by name."""
        return asdict(self)


def compute(db_path: str, until_tick: int | None = None) -> Metrics:
    """The operational metrics of the run stored in `db_path`.

    With `until_tick`, only the ticks up to it count, and the orders and
    decisions of those ticks. Besides the history, the metrics need the run's
    starting cash, which the plant stores in `run_info` when it starts.
    """
    with read_only(db_path) as conn:
        starting_cash = float(_run_value(conn, "starting_cash", db_path))
        last = _last_tick(conn, until_tick)
        params = {"last": last}
        plant: Sums = defaultdict(float, _rows(conn, PLANT_QUERY, params)[0])
        cash = conn.execute(CASH_QUERY, params).fetchone()
        machines = _rows(conn, MACHINES_QUERY, params)
        groups = _group_sums(conn, params, machines)
        refused, changes = _decisions(conn, params)
    ticks = int(plant["ticks"])
    for sums in groups.values():
        for key, value in sums.items():
            if key not in PLANT_TOTALS:
                plant[key] += value
    return Metrics(
        **_measures(plant, ticks, plant["running_cost"]),
        ticks=ticks,
        starting_cash=starting_cash,
        final_cash=cash[0] if cash else starting_cash,
        running_cost=round(plant["running_cost"], 2),
        refused_actions=refused,
        claude_changes=changes,
        groups={name: GroupMetrics(**_measures(sums, ticks)) for name, sums in groups.items()},
        machines={row["name"]: _machine(row) for row in machines},
    )


def _last_tick(conn: sqlite3.Connection, until_tick: int | None) -> int:
    """The run's last tick in the history, at most `until_tick`; -1 when none was run."""
    last = conn.execute(LAST_TICK_QUERY, {"until": until_tick}).fetchone()[0]
    return -1 if last is None else last


def _rows(conn: sqlite3.Connection, sql: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A query's rows, each as a dict by column name."""
    cursor = conn.execute(sql, params)
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor]


def _group_sums(
    conn: sqlite3.Connection, params: Mapping[str, Any], machines: list[dict[str, Any]]
) -> dict[str, Sums]:
    """Each machine group's sums: its machines', then its orders', jobs' and families'.

    Groups come in the order of their first machine.
    """
    groups: dict[str, Sums] = {}
    for row in machines:
        _add(groups.setdefault(row["machine_group"], defaultdict(float)), row)
    for sql in (ORDERS_QUERY, JOBS_QUERY, FAMILIES_QUERY):
        for row in _rows(conn, sql, params):
            _add(groups.setdefault(row["name"], defaultdict(float)), row)
    return groups


def _add(sums: Sums, row: Mapping[str, Any]) -> None:
    """Add a row's numbers to `sums`, leaving out its names and rate."""
    for key, value in row.items():
        if key not in ("name", "machine_group", "rate"):
            sums[key] += value


def _measures(sums: Sums, ticks: int, running_cost: float = 0.0) -> dict[str, Any]:
    """`GroupMetrics`' fields from the sums of a group or the plant over `ticks` ticks."""
    money = {key: round(sums[key], 2) for key in MONEY}
    counts = {key: int(sums[key]) for key in COUNTS}
    costs = sum(money[key] for key in MONEY if key != "revenue") + running_cost
    closed = ("orders_shipped", "orders_lost", "orders_cancelled")
    return (
        money
        | counts
        | {
            "profit": round(money["revenue"] - costs, 2),
            "orders_open": counts["orders_placed"] - sum(counts[key] for key in closed),
            "on_time_delivery_pct": _ratio(sums["orders_on_time"], sums["orders_due"], 100),
            "mean_lateness_ticks": _ratio(sums["ticks_late"], sums["orders_shipped_late"]),
            "fill_rate_pct": _ratio(sums["stock_units_filled"], sums["stock_units_ordered"], 100),
            "utilization_pct": _ratio(sums["units_made"], sums["capacity"], 100),
            "changeover_ticks": sums["changeover_ticks"],
            "average_stock": _ratio(sums["stock_ticks"], ticks),
        }
    )


def _machine(row: Mapping[str, Any]) -> MachineMetrics:
    return MachineMetrics(
        machine_group=row["machine_group"],
        rate=int(row["rate"]),
        units_made=int(row["units_made"]),
        utilization_pct=_ratio(row["units_made"], row["capacity"], 100),
        changeover_ticks=row["changeover_ticks"],
        downtime_ticks=int(row["downtime_ticks"]),
        breakdowns=int(row["breakdowns"]),
        repairs=int(row["repairs"]),
        repair_cost=round(row["repair_cost"], 2),
    )


def _ratio(part: float, whole: float, scale: float = 1) -> float | None:
    """`part / whole * scale`, or None when there is nothing to divide by."""
    return part / whole * scale if whole > 0 else None


def _decisions(conn: sqlite3.Connection, params: Mapping[str, Any]) -> tuple[int, dict[str, int]]:
    """The actions the plant refused, and Claude's changes by kind (none if there is no log).
    What else it did as the operator, dropping a lock or setting the autopilot, is no change to
    the schedule and isn't counted."""
    changes = dict.fromkeys(CHANGE_KINDS, 0)
    has_log = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'decisions'"
    ).fetchone()
    if not has_log:
        return 0, changes
    refused = conn.execute(REFUSED_QUERY, params).fetchone()[0]
    made = dict(conn.execute(CHANGES_QUERY, params).fetchall())
    return refused, {kind: made.get(kind, 0) for kind in changes}


@contextmanager
def read_only(db_path: str) -> Iterator[sqlite3.Connection]:
    """A read-only connection to an existing plant file of this schema version, closed after use.

    A file of another version is refused, never backed up or changed.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"No plant history at {db_path}.")
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"{db_path} has schema version {version}; only version {SCHEMA_VERSION} "
                "can be read."
            )
        yield conn


def _run_value(conn: sqlite3.Connection, key: str, db_path: str) -> str:
    """A value the plant stored in `run_info` when it started."""
    row = conn.execute("SELECT value FROM run_info WHERE key = ?", (key,)).fetchone()
    if row is None:
        raise ValueError(
            f"{db_path} has no {key!r} in run_info: the plant stores it when it starts."
        )
    return row[0]
