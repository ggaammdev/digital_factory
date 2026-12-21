"""The plant's history: what happened at each tick, stored in a SQLite file.

The plant runs; `History` stores. A plant given no history writes nothing,
so a throwaway copy of a plant can run without touching the file. The file
holds six tables:

- `run_info`: what defines the run, one row per key: the plant's seed, its
  config's name, when it started, its starting cash, and its counts of SKUs,
  product families, machine groups and machines.
- `ticks`: one row per tick, the plant's totals for it.
- `family_ticks`: one row per tick and product family, every family every
  tick: its units ordered, shipped and lost, and its stock, holding cost,
  open orders and late orders at the tick's end.
- `machine_ticks`: one row per tick and machine: its units made, the
  capacity it spent changing over, whether it was broken, its repairs and
  its health at the tick's end.
- `orders`: one row per order, written when it arrives and written again
  when it ships, is lost or is cancelled.
- `jobs`: one row per job, written when it is queued and written again when
  it changes: moved, held, released, started, finished or cancelled.

The plant hands over each tick's rows, with the orders and jobs new or
changed since the last write that succeeded, as one `TickLog`, which is
written in one transaction with one statement per table. A failed write is
logged and counted in `History.failed_writes`, and doesn't stop the plant;
its order and job rows go out again with the next tick, but its tick, family
and machine rows are lost, so a run with a failed write has a history with
gaps. Every run restarts the clock at 0
and the numbering of orders and jobs, so a row an earlier run wrote to the
same file is replaced, not kept beside the new one.

The file carries a schema version in `PRAGMA user_version`. A file written
with another version is not changed or deleted: it is renamed to
`<name>.bak-<version>` and a new file is started. The decision log keeps its
table in the same file, so the version covers that table too. Whatever is
stored in the file calls `prepare_file` before creating its tables, so the
history and the decision log can be opened in either order.
"""

import logging
import os
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, fields
from typing import Any

SCHEMA_VERSION = 5

# Each table's columns, with their SQLite types; the first ones form its key.
_TICKS = (
    "tick INTEGER",
    "cash REAL",  # at the end of the tick, after its costs
    "revenue REAL",  # the full price of what shipped
    "penalties REAL",  # what late shipping took off the revenue
    "materials_cost REAL",
    "running_cost REAL",
    "holding_cost REAL",
    "repair_cost REAL",
    "repairs INTEGER",
    "breakdowns INTEGER",
    "orders_placed INTEGER",
    "orders_shipped INTEGER",  # in full, or a stock order in part
    "orders_shipped_late INTEGER",
    "orders_cancelled INTEGER",
    "units_made INTEGER",
    "units_shipped INTEGER",
    "units_lost INTEGER",  # units of stock orders that stock couldn't fill
    "units_in_stock INTEGER",  # at the end of the tick
    "jobs_started INTEGER",
    "jobs_finished INTEGER",
    "jobs_queued INTEGER",  # queued and held, at the end of the tick
)
_FAMILY_TICKS = (
    "tick INTEGER",
    "family TEXT",
    "kind TEXT",  # "stock" or "order"
    "machine_group TEXT",
    "units_ordered INTEGER",
    "units_shipped INTEGER",
    "units_lost INTEGER",
    "stock INTEGER",  # at the end of the tick
    "holding_cost REAL",
    "open_orders INTEGER",  # at the end of the tick
    "late_orders INTEGER",  # open at the end of the tick and due at it or before
)
_MACHINE_TICKS = (
    "tick INTEGER",
    "machine TEXT",
    "machine_group TEXT",
    "rate INTEGER",  # units it can make a tick: utilization is units_made / rate
    "units_made INTEGER",
    "changeover_units INTEGER",  # capacity spent changing over, in units
    "busy INTEGER",  # 1 when it made units
    "changing_over INTEGER",  # 1 when it spent capacity changing over
    "broken INTEGER",  # 1 when broken through the tick's work, so it made nothing
    "broke_down INTEGER",  # 1 when it broke down at the start of the tick's work
    "repairs INTEGER",
    "repair_cost REAL",
    "health REAL",  # at the end of the tick
)
_ORDERS = (
    "id TEXT",
    "sku TEXT",
    "family TEXT",
    "kind TEXT",
    "machine_group TEXT",  # its family's group
    "qty INTEGER",
    "price REAL",  # $ per unit, the rush premium included
    "rush INTEGER",
    "placed_at INTEGER",
    "due_at INTEGER",
    "status TEXT",  # "open", "shipped" (a stock order: some units filled), "lost" or "cancelled"
    "job TEXT",  # the job it shipped from or was assigned to when cancelled; NULL if none
    "shipped_at INTEGER",
    "cancelled_at INTEGER",
    "units_filled INTEGER",  # units shipped
    "units_lost INTEGER",  # a stock order's units that stock couldn't fill
    "revenue REAL",  # the full price of the units shipped
    "penalty REAL",  # what late shipping took off it
)
_JOBS = (
    "id TEXT",
    "machine TEXT",
    "machine_group TEXT",
    "family TEXT",
    "sku TEXT",
    "qty INTEGER",
    "orders INTEGER",  # the open orders it is made for; 0 for a job for stock
    "status TEXT",  # "queued", "held", "running", "finished" or "cancelled"
    "queued_at INTEGER",
    "started_at INTEGER",
    "finished_at INTEGER",
    "cancelled_at INTEGER",
    "materials_cost REAL",  # paid when it started
)
_SCHEMA = {
    "run_info": (("key TEXT", "value TEXT"), 1),
    "ticks": (_TICKS, 1),
    "family_ticks": (_FAMILY_TICKS, 2),
    "machine_ticks": (_MACHINE_TICKS, 2),
    "orders": (_ORDERS, 1),
    "jobs": (_JOBS, 1),
}
TABLES = tuple(_SCHEMA)
# The columns of each table a tick writes, by name.
COLUMNS = {
    table: tuple(column.split()[0] for column in columns)
    for table, (columns, _) in _SCHEMA.items()
    if table != "run_info"
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TickLog:
    """One tick's rows for the history, each a mapping from a table's column names to values.

    `ticks` holds the tick's one row of totals; `family_ticks` and
    `machine_ticks` a row per family and machine; `orders` and `jobs` the
    rows of the orders and jobs new or changed since the last write that
    succeeded, as they are now. A row may hold other keys besides its
    table's columns.
    """

    ticks: Sequence[Mapping[str, Any]]
    family_ticks: Sequence[Mapping[str, Any]]
    machine_ticks: Sequence[Mapping[str, Any]]
    orders: Sequence[Mapping[str, Any]]
    jobs: Sequence[Mapping[str, Any]]


def _create(table: str) -> str:
    """The CREATE TABLE statement of a table in `_SCHEMA`."""
    columns, key = _SCHEMA[table]
    names = ", ".join(column.split()[0] for column in columns[:key])
    return f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(columns)}, PRIMARY KEY ({names}))"


def _insert(table: str, columns: tuple[str, ...]) -> str:
    """An INSERT OR REPLACE of one row into `table`, with a placeholder per column."""
    placeholders = ", ".join("?" for _ in columns)
    return f"INSERT OR REPLACE INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"


def schema_version(db_path: str) -> int:
    """The schema version stored in a SQLite file (0 if none was set)."""
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute("PRAGMA user_version").fetchone()[0]


def backup_path(db_path: str, version: int) -> str:
    """A free name for the backup of a file with this schema version.

    `<name>.bak-<version>`, or `<name>.bak-<version>-<n>` when an earlier
    backup already holds that name, so no backup is ever overwritten.
    """
    path = f"{db_path}.bak-{version}"
    n = 1
    while os.path.exists(path):
        path = f"{db_path}.bak-{version}-{n}"
        n += 1
    return path


@contextmanager
def connection(db_path: str) -> Iterator[sqlite3.Connection]:
    """A connection that commits when the block succeeds and is always closed."""
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def prepare_file(db_path: str) -> None:
    """Make `db_path` a file of this schema version, ready for tables.

    A file of another version is renamed to a backup (see `backup_path`) and a
    new file is started. A file of this version is left as it is, so a second
    call on the same file changes nothing.
    """
    if os.path.exists(db_path):
        version = schema_version(db_path)
        if version == SCHEMA_VERSION:
            return
        backup = backup_path(db_path, version)
        os.rename(db_path, backup)
        logger.warning(
            "%s has schema version %d, not %d: renamed it to %s and started a new file.",
            db_path,
            version,
            SCHEMA_VERSION,
            backup,
        )
    with connection(db_path) as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


class History:
    """The SQLite history of a plant (see the module's docstring)."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self.failed_writes = 0  # writes that failed, each logged: the file has gaps if any
        prepare_file(db_path)
        with connection(db_path) as conn:
            for table in TABLES:
                conn.execute(_create(table))

    def log_run_info(self, info: Mapping[str, object]) -> None:
        """Store what defines the run, one row per key, each value as text.

        A key stored by an earlier run on the same file is replaced. A failed
        write is logged and counted in `failed_writes`, and doesn't stop the
        plant.
        """
        rows = [(key, str(value)) for key, value in info.items()]
        try:
            with connection(self.db_path) as conn:
                conn.executemany(_insert("run_info", ("key", "value")), rows)
        except sqlite3.Error as e:
            self.failed_writes += 1
            logger.error("Failed to log run info: %s", e)

    def run_info(self) -> dict[str, str]:
        """What defines the run, as stored: key -> value."""
        with connection(self.db_path) as conn:
            return dict(conn.execute("SELECT key, value FROM run_info"))

    def log_tick(self, log: TickLog) -> bool:
        """Store one tick's rows, in one transaction: a statement per table.

        Returns whether they were stored. A failed write stores none of them;
        it is logged and counted in `failed_writes`, and doesn't stop the
        plant.
        """
        rows = {
            table: [tuple(row[column] for column in COLUMNS[table]) for row in getattr(log, table)]
            for table in (field.name for field in fields(log))
        }
        try:
            with connection(self.db_path) as conn:
                for table, table_rows in rows.items():
                    conn.executemany(_insert(table, COLUMNS[table]), table_rows)
        except sqlite3.Error as e:
            self.failed_writes += 1
            logger.error("Failed to log a tick: %s", e)
            return False
        return True
