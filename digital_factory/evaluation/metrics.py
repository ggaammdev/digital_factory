"""Operational metrics of a run, computed from its plant's SQLite file.

The numbers a plant manager asks for: profit, revenue and costs, how much of
the demand was met, how busy the line was, how many units it finished, how
much stock waited, and how many actions the plant refused. They come from the
history the plant wrote (`plant/history.py`) and from the decision log in the
same file, so they can be computed for any run from its file alone.

The file is only read: it is opened read-only, and a file of another schema
version is refused rather than backed up.
"""

import json
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from digital_factory.plant.history import SCHEMA_VERSION

TICKS_QUERY = """
    SELECT f.tick, f.cash_balance, f.inventory, f.units_in_production,
           s.demand, s.units_sold, s.units_finished, s.revenue,
           s.running_cost, s.holding_cost, s.repairs, s.repair_cost
    FROM factory_history f JOIN sales_history s USING (tick)
    WHERE ? IS NULL OR f.tick <= ?
    ORDER BY f.tick
"""


@dataclass(frozen=True)
class TickRow:
    """One tick of the history: the plant's state at its end, and what the tick sold and cost."""

    tick: int
    cash: float
    stock: int  # finished units not yet sold, at the end of the tick
    units_in_production: int  # at the end of the tick
    demand: int
    units_sold: int
    units_finished: int
    revenue: float
    running_cost: float
    storage_cost: float
    repairs: int  # repairs made since the previous tick
    repair_cost: float


@dataclass(frozen=True)
class Metrics:
    """Operational metrics of a run, over the ticks it covers.

    Money is in dollars and percentages run from 0 to 100. A ratio with
    nothing to divide by is None: met demand when no unit was demanded, the
    per-tick numbers when no tick has passed, utilization with no capacity.
    Profit counts cash only: unsold stock and units still in production are
    reported beside it, not valued in it.
    """

    ticks: int
    starting_cash: float
    final_cash: float
    profit: float  # final cash minus starting cash
    unsold_stock: int  # units in stock after the last tick
    units_in_production: int  # units in production after the last tick
    revenue: float
    running_cost: float
    storage_cost: float
    repairs: int
    repair_cost: float
    units_demanded: int
    units_sold: int
    met_demand_pct: float | None  # units sold / units demanded
    lost_demand: int  # units demanded and not sold
    units_finished: int
    line_utilization_pct: float | None  # mean over ticks of units on the line / capacity
    throughput: float | None  # units finished per tick
    average_stock: float | None  # mean over ticks of the stock at the tick's end
    refused_actions: int  # actions in the decision log the plant refused


def compute(db_path: str, until_tick: int | None = None) -> Metrics:
    """The operational metrics of the run stored in `db_path`.

    Besides the ticks, they need the run's starting cash and capacity, which
    the plant stores in `run_info` when it starts. With `until_tick`, only
    the ticks up to it count, and the decisions made before it. The chat UI's
    file is shared by every session, each restarting at tick 0 and replacing
    the rows it reaches, so rows past a session's current tick were left by an
    earlier session.
    """
    with _read_only(db_path) as conn:
        info = dict(conn.execute("SELECT key, value FROM run_info"))
        rows = [TickRow(*row) for row in conn.execute(TICKS_QUERY, (until_tick, until_tick))]
        refused = _refused_actions(conn, until_tick)
    return summarize(
        rows,
        starting_cash=float(_run_value(info, "starting_cash", db_path)),
        capacity=int(_run_value(info, "capacity", db_path)),
        refused_actions=refused,
    )


def summarize(
    rows: Sequence[TickRow], starting_cash: float, capacity: int, refused_actions: int = 0
) -> Metrics:
    """The metrics of these ticks, in order, for a plant with this starting cash and capacity.

    A unit is on the line during a tick if it is still in production at the
    tick's end or finished in it, so a line kept full reads 100% even in the
    ticks where a job finishes.
    """
    ticks = len(rows)
    last = rows[-1] if rows else None
    final_cash = last.cash if last else starting_cash
    demanded = sum(row.demand for row in rows)
    sold = sum(row.units_sold for row in rows)
    finished = sum(row.units_finished for row in rows)
    on_line = sum(row.units_in_production + row.units_finished for row in rows)
    return Metrics(
        ticks=ticks,
        starting_cash=starting_cash,
        final_cash=round(final_cash, 2),
        profit=round(final_cash - starting_cash, 2),
        unsold_stock=last.stock if last else 0,
        units_in_production=last.units_in_production if last else 0,
        revenue=round(sum(row.revenue for row in rows), 2),
        running_cost=round(sum(row.running_cost for row in rows), 2),
        storage_cost=round(sum(row.storage_cost for row in rows), 2),
        repairs=sum(row.repairs for row in rows),
        repair_cost=round(sum(row.repair_cost for row in rows), 2),
        units_demanded=demanded,
        units_sold=sold,
        met_demand_pct=_ratio(sold, demanded, 100),
        lost_demand=demanded - sold,
        units_finished=finished,
        line_utilization_pct=_ratio(on_line, ticks * capacity, 100),
        throughput=_ratio(finished, ticks),
        average_stock=_ratio(sum(row.stock for row in rows), ticks),
        refused_actions=refused_actions,
    )


def _ratio(part: float, whole: float, scale: float = 1) -> float | None:
    """`part / whole * scale`, or None when there is nothing to divide by."""
    return part / whole * scale if whole > 0 else None


@contextmanager
def _read_only(db_path: str) -> Iterator[sqlite3.Connection]:
    """A read-only connection to an existing file of this schema version, closed after use."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"No plant history at {db_path}.")
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"{db_path} has schema version {version}; the metrics need version "
                f"{SCHEMA_VERSION}."
            )
        yield conn


def _run_value(info: dict[str, str], key: str, db_path: str) -> str:
    if key not in info:
        raise ValueError(
            f"{db_path} has no {key!r} in run_info: the plant stores it when it starts."
        )
    return info[key]


def _refused_actions(conn: sqlite3.Connection, until_tick: int | None) -> int:
    """The actions in the decision log that the plant refused (none if there is no log)."""
    has_log = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'decisions'"
    ).fetchone()
    if not has_log:
        return 0
    rows = conn.execute(
        "SELECT actions FROM decisions WHERE ? IS NULL OR tick < ?", (until_tick, until_tick)
    )
    return sum(not action["ok"] for (actions,) in rows for action in json.loads(actions))
