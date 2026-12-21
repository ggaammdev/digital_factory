"""The plant's history: what happened at each tick, stored in a SQLite file.

The plant simulates; `History` stores. A plant given no history writes
nothing, so a throwaway copy of a plant can run without touching the file.
Each tick has the plant's totals (`factory_history`, `sales_history`), a
row per product (`product_history`) and a row per machine
(`machine_history`). Besides the ticks, the file holds what defines the run
(`run_info`): the plant's seed, its config's name, when it started, and its
starting cash and capacity, which the operational metrics need besides the
ticks.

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
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager

from digital_factory.v1.plant.interface import (
    MACHINE_WORK,
    PRODUCT_SALES,
    Snapshot,
    machine_work,
    product_sales,
)

SCHEMA_VERSION = 4

TABLES = (
    # The plant's state at the end of each tick. `inventory` is the stock of
    # every product and `units_in_production` the units on every machine;
    # `machine_health` is the health of a plant's one machine (NULL with
    # several: see machine_history).
    """
    CREATE TABLE IF NOT EXISTS factory_history (
        tick INTEGER PRIMARY KEY,
        cash_balance REAL,
        inventory INTEGER,
        machine_health REAL,
        active_jobs_count INTEGER,
        shift TEXT,
        units_in_production INTEGER
    )
    """,
    # Each job's latest status. Units are sold from the shared stock, so a
    # job's revenue isn't tracked: see sales_history.
    """
    CREATE TABLE IF NOT EXISTS job_history (
        job_id TEXT PRIMARY KEY,
        start_tick INTEGER,
        end_tick INTEGER,
        status TEXT,
        revenue REAL,
        cost REAL
    )
    """,
    # What each tick's market wanted, what was finished and sold, and what the
    # tick cost, over every product. `price` is the price of a plant's one
    # product (NULL with several: see product_history). Repairs are those
    # made since the previous tick.
    """
    CREATE TABLE IF NOT EXISTS sales_history (
        tick INTEGER PRIMARY KEY,
        demand INTEGER,
        price REAL,
        units_sold INTEGER,
        revenue REAL,
        running_cost REAL,
        holding_cost REAL,
        units_finished INTEGER,
        repairs INTEGER,
        repair_cost REAL
    )
    """,
    # Each product's market, sales and storage in each tick, and its stock at
    # the tick's end.
    """
    CREATE TABLE IF NOT EXISTS product_history (
        tick INTEGER,
        product TEXT,
        demand INTEGER,
        price REAL,
        units_sold INTEGER,
        revenue REAL,
        holding_cost REAL,
        units_finished INTEGER,
        stock INTEGER,
        PRIMARY KEY (tick, product)
    )
    """,
    # Each machine's state at the end of each tick, and what it did in the
    # tick: units finished on it, and the repairs and changeovers since the
    # previous tick. `broken` is 1 when it had broken down (a machine breaks
    # down at the start of a tick, so its jobs were paused all tick).
    """
    CREATE TABLE IF NOT EXISTS machine_history (
        tick INTEGER,
        machine TEXT,
        health REAL,
        units_in_production INTEGER,
        broken INTEGER,
        capacity INTEGER,
        units_finished INTEGER,
        repairs INTEGER,
        repair_cost REAL,
        changeovers INTEGER,
        PRIMARY KEY (tick, machine)
    )
    """,
    # What defines the run: its seed, its config's name, when it started, its
    # starting cash and its capacity.
    """
    CREATE TABLE IF NOT EXISTS run_info (
        key TEXT PRIMARY KEY,
        value TEXT
    )
    """,
)

STATE_COLUMNS = (
    "tick",
    "cash_balance",
    "inventory",
    "machine_health",
    "active_jobs_count",
    "shift",
    "units_in_production",
)
SALES_COLUMNS = (
    "tick",
    "demand",
    "price",
    "units_sold",
    "revenue",
    "running_cost",
    "holding_cost",
    "units_finished",
    "repairs",
    "repair_cost",
)
PRODUCT_COLUMNS = ("tick", "product", *PRODUCT_SALES, "stock")
MACHINE_COLUMNS = (
    "tick",
    "machine",
    "health",
    "units_in_production",
    "broken",
    "capacity",
    *MACHINE_WORK,
)

logger = logging.getLogger(__name__)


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
    """The SQLite history of a plant: its state, sales and jobs per tick."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        prepare_file(db_path)
        with connection(db_path) as conn:
            for table in TABLES:
                conn.execute(table)

    def log_run_info(self, info: Mapping[str, object]) -> None:
        """Store what defines the run, one row per key, each value as text.

        A key stored by an earlier run on the same file is replaced. A failed
        write is logged and doesn't stop the plant.
        """
        rows = [(key, str(value)) for key, value in info.items()]
        try:
            with connection(self.db_path) as conn:
                conn.executemany("INSERT OR REPLACE INTO run_info (key, value) VALUES (?, ?)", rows)
        except sqlite3.Error as e:
            logger.error("Failed to log run info: %s", e)

    def run_info(self) -> dict[str, str]:
        """What defines the run, as stored: key -> value."""
        with connection(self.db_path) as conn:
            return dict(conn.execute("SELECT key, value FROM run_info"))

    def log_state(self, snapshot: Snapshot) -> None:
        """Store the plant's state and the sales and costs of the tick that just ended.

        A row of totals, a row per product and a row per machine. A failed
        write is logged and doesn't stop the plant.
        """
        # Every run restarts the clock at 0, so a tick logged by an earlier
        # run is replaced rather than rejected as a duplicate.
        try:
            with connection(self.db_path) as conn:
                conn.execute(_insert("factory_history", STATE_COLUMNS), _state_row(snapshot))
                conn.execute(_insert("sales_history", SALES_COLUMNS), _sales_row(snapshot))
                conn.executemany(
                    _insert("product_history", PRODUCT_COLUMNS), _product_rows(snapshot)
                )
                conn.executemany(
                    _insert("machine_history", MACHINE_COLUMNS), _machine_rows(snapshot)
                )
        except sqlite3.Error as e:
            logger.error("Failed to log state: %s", e)

    def log_job(
        self, job_id: str, start_tick: int, end_tick: int, status: str, cost: float
    ) -> None:
        """Store a job's latest status: STARTED, CANCELLED or COMPLETED.

        A failed write is logged and doesn't stop the plant.
        """
        try:
            with connection(self.db_path) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO job_history (job_id, start_tick, end_tick, status, "
                    "revenue, cost) VALUES (?, ?, ?, ?, 0, ?)",
                    (job_id, start_tick, end_tick, status, cost),
                )
        except sqlite3.Error as e:
            logger.error("Failed to log job: %s", e)


def _state_row(snapshot: Snapshot) -> tuple:
    machines = snapshot.machines
    return (
        snapshot.tick,
        snapshot.cash,
        sum(snapshot.stock.values()),
        machines[0].health if len(machines) == 1 else None,
        len(snapshot.jobs),
        snapshot.shift,
        sum(machine.in_production for machine in machines),
    )


def _sales_row(snapshot: Snapshot) -> tuple:
    # The tick's totals; with several products there is no one price.
    last = {"price": None, **snapshot.last_tick}
    return tuple(last[key] for key in SALES_COLUMNS)


def _product_rows(snapshot: Snapshot) -> list[tuple]:
    return [
        (
            snapshot.tick,
            product,
            *(sales[key] for key in PRODUCT_SALES),
            snapshot.stock[product],
        )
        for product, sales in product_sales(snapshot).items()
    ]


def _machine_rows(snapshot: Snapshot) -> list[tuple]:
    work = machine_work(snapshot)
    return [
        (
            snapshot.tick,
            machine.name,
            machine.health,
            machine.in_production,
            int(machine.broken),
            machine.capacity,
            *(work[machine.name][key] for key in MACHINE_WORK),
        )
        for machine in snapshot.machines
    ]
