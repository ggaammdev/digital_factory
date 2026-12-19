"""The plant's history: what happened at each tick, stored in a SQLite file.

The plant simulates; `History` stores. A plant given no history writes
nothing, so a throwaway copy of a plant can run without touching the file.

The file carries a schema version in `PRAGMA user_version`. A file written
with another version is not changed or deleted: it is renamed to
`<name>.bak-<version>` and a new file is started.
"""

import logging
import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from digital_factory.plant.interface import Snapshot

SCHEMA_VERSION = 1

TABLES = (
    # The plant's state at the end of each tick.
    """
    CREATE TABLE IF NOT EXISTS factory_history (
        tick INTEGER PRIMARY KEY,
        cash_balance REAL,
        inventory INTEGER,
        machine_health REAL,
        active_jobs_count INTEGER,
        shift TEXT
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
    # What each tick's market wanted, what sold, and what the tick cost.
    """
    CREATE TABLE IF NOT EXISTS sales_history (
        tick INTEGER PRIMARY KEY,
        demand INTEGER,
        price REAL,
        units_sold INTEGER,
        revenue REAL,
        running_cost REAL,
        holding_cost REAL
    )
    """,
)

SALES_COLUMNS = ("tick", "demand", "price", "units_sold", "revenue", "running_cost", "holding_cost")

logger = logging.getLogger(__name__)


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


class History:
    """The SQLite history of a plant: its state, sales and jobs per tick."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._back_up_other_version()
        with self._connection() as conn:
            for table in TABLES:
                conn.execute(table)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _back_up_other_version(self) -> None:
        """Rename an existing file of another schema version, so a new one starts."""
        if not os.path.exists(self.db_path):
            return
        version = schema_version(self.db_path)
        if version != SCHEMA_VERSION:
            backup = backup_path(self.db_path, version)
            os.rename(self.db_path, backup)
            logger.warning(
                "%s has schema version %d, not %d: renamed it to %s and started a new file.",
                self.db_path,
                version,
                SCHEMA_VERSION,
                backup,
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """A connection that commits when the block succeeds and is always closed."""
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def log_state(self, snapshot: Snapshot) -> None:
        """Store the plant's state and the sales and costs of the tick that just ended.

        A failed write is logged and doesn't stop the plant.
        """
        # Every run restarts the clock at 0, so a tick logged by an earlier
        # run is replaced rather than rejected as a duplicate.
        state = (
            snapshot.tick,
            snapshot.cash,
            sum(snapshot.stock.values()),
            snapshot.machines[0].health,  # the plant has one machine for now
            len(snapshot.jobs),
            snapshot.shift,
        )
        sales = tuple(snapshot.last_tick[key] for key in SALES_COLUMNS)
        try:
            with self._connection() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO factory_history (tick, cash_balance, inventory, "
                    "machine_health, active_jobs_count, shift) VALUES (?, ?, ?, ?, ?, ?)",
                    state,
                )
                conn.execute(
                    f"INSERT OR REPLACE INTO sales_history ({', '.join(SALES_COLUMNS)}) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    sales,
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
            with self._connection() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO job_history (job_id, start_tick, end_tick, status, "
                    "revenue, cost) VALUES (?, ?, ?, ?, 0, ?)",
                    (job_id, start_tick, end_tick, status, cost),
                )
        except sqlite3.Error as e:
            logger.error("Failed to log job: %s", e)
