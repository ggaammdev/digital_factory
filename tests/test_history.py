"""Tests for the plant's SQLite history: its tables against the plant's own figures, the
schema version, and a failed write."""

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest import mock

from digital_factory.plant import history as history_module
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import SCHEMA_VERSION, TABLES, History, schema_version
from digital_factory.plant.interface import Action

ROOT = Path(__file__).resolve().parents[1]
TICKS = 20


def queue_new_orders(plant):
    """Repair each broken machine, then queue one job per unassigned open order, at the end of
    the queue of the least loaded machine of its group (the fewest units queued per unit of
    rate)."""
    snapshot, config = plant.snapshot(), plant.config
    load_of = {machine.name: 0 for machine in snapshot.machines}
    for job in snapshot.jobs:
        load_of[job.machine] += job.qty
    for machine in snapshot.machines:
        if machine.broken:
            plant.apply(Action("repair_machine", {"machine": machine.name}))
    for order in snapshot.orders:
        if order.job is not None:
            continue
        machines = config.machines_of(config.family(order.family).group)
        target = min(machines, key=lambda machine: load_of[machine.name] / machine.rate)
        args = {"machine": target.name, "sku": order.sku, "qty": order.qty, "orders": [order.id]}
        result = plant.apply(Action("queue_job", args))
        assert result.ok, result.message
        load_of[target.name] += order.qty


def make_db(path, version):
    """A SQLite file with one row of old data and this schema version."""
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE old_data (x INTEGER)")
        conn.execute("INSERT INTO old_data VALUES (42)")
        conn.execute(f"PRAGMA user_version = {version}")
        conn.commit()


def tables(path):
    with closing(sqlite3.connect(path)) as conn:
        sql = "SELECT name FROM sqlite_master WHERE type = 'table'"
        return {row[0] for row in conn.execute(sql)}


class HistoryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.path = os.path.join(folder.name, "plant.db")
        self.config = load(ROOT / "configs" / "small.toml")


class TestSchema(HistoryTest):
    def test_a_version_4_file_is_renamed_and_a_new_one_started(self):
        make_db(self.path, 4)

        with self.assertLogs("digital_factory.plant.history", "WARNING") as logs:
            History(self.path)

        self.assertIn("has schema version 4, not 5: renamed it to", logs.output[0])

        self.assertEqual(tables(self.path + ".bak-4"), {"old_data"})  # the old file, unchanged
        self.assertEqual((schema_version(self.path), SCHEMA_VERSION), (5, 5))
        self.assertEqual(tables(self.path), set(TABLES))
        self.assertEqual(len(TABLES), 6)

    def test_a_plant_stores_its_run_and_one_without_a_history_writes_nothing(self):
        history = History(self.path)
        EmulatedPlant(self.config, seed=3, history=history)
        info = history.run_info()
        self.assertRegex(info.pop("started_at"), r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
        expected = {"seed": 3, "config": "small", "starting_cash": self.config.starting_cash,
                    "skus": 20, "families": 4, "groups": 2, "machines": 4}  # fmt: skip
        self.assertEqual(info, {key: str(value) for key, value in expected.items()})

        empty = os.path.join(self.folder, "empty")
        os.mkdir(empty)
        cwd = os.getcwd()
        os.chdir(empty)
        self.addCleanup(os.chdir, cwd)
        plant = EmulatedPlant(self.config, seed=0)
        queue_new_orders(plant)
        plant.tick()
        self.assertEqual(os.listdir(empty), [])


# The plant's tick totals, each with a query that adds up the history's rows to it per tick.
SUMS = {
    "units_shipped": "SELECT tick, SUM(units_shipped) FROM family_ticks GROUP BY tick",
    "units_lost": "SELECT tick, SUM(units_lost) FROM family_ticks GROUP BY tick",
    "units_in_stock": "SELECT tick, SUM(stock) FROM family_ticks GROUP BY tick",
    "holding_cost": "SELECT tick, SUM(holding_cost) FROM family_ticks GROUP BY tick",
    "units_made": "SELECT tick, SUM(units_made) FROM machine_ticks GROUP BY tick",
    "breakdowns": "SELECT tick, SUM(broke_down) FROM machine_ticks GROUP BY tick",
    "repairs": "SELECT tick, SUM(repairs) FROM machine_ticks GROUP BY tick",
    "repair_cost": "SELECT tick, SUM(repair_cost) FROM machine_ticks GROUP BY tick",
    "orders_placed": "SELECT placed_at, COUNT(*) FROM orders GROUP BY placed_at",
    "orders_shipped": "SELECT shipped_at, COUNT(*) FROM orders GROUP BY shipped_at",
    "orders_shipped_late": (
        "SELECT shipped_at, COUNT(*) FROM orders WHERE shipped_at > due_at GROUP BY shipped_at"
    ),
    "orders_cancelled": "SELECT cancelled_at, COUNT(*) FROM orders GROUP BY cancelled_at",
    "revenue": "SELECT shipped_at, SUM(revenue) FROM orders GROUP BY shipped_at",
    "penalties": "SELECT shipped_at, SUM(penalty) FROM orders GROUP BY shipped_at",
    "jobs_started": "SELECT started_at, COUNT(*) FROM jobs GROUP BY started_at",
    "materials_cost": "SELECT started_at, SUM(materials_cost) FROM jobs GROUP BY started_at",
    "jobs_finished": "SELECT finished_at, COUNT(*) FROM jobs GROUP BY finished_at",
}


class TestTotals(HistoryTest):
    def act(self, plant, kind, **args):
        result = plant.apply(Action(kind, args))
        self.assertTrue(result.ok, result.message)

    def test_after_20_ticks_the_tables_totals_equal_the_plants_own(self):
        # The small plant with shorter due times and faster wear, so that 20 ticks see late
        # and cancelled orders, breakdowns and repairs besides orders shipped and lost.
        families = [replace(f, due_in=(2, 6), cancel_after=4) if f.kind == "order" else f
                    for f in self.config.families]  # fmt: skip
        machines = [replace(m, wear_per_unit=1.0) for m in self.config.machines]
        self.config = replace(self.config, families=tuple(families), machines=tuple(machines))
        plant = EmulatedPlant(self.config, seed=0, history=History(self.path))
        held, totals, families, machines = [], [], [], []
        for tick in range(TICKS):
            queue_new_orders(plant)
            if tick == 0:  # stock for the first SKU of each stock family
                self.act(plant, "queue_job", machine="M01", sku="F002-001", qty=30, orders=[])
                self.act(plant, "queue_job", machine="M03", sku="F004-001", qty=30, orders=[])
            if tick == 2:  # jobs held for 10 ticks: their orders are late or cancelled
                held = [job.id for job in plant.snapshot().jobs if job.state == "queued"]
                for job in held:
                    self.act(plant, "hold_job", job=job)
            if tick == 5:  # a cancelled job, whose orders are queued again at the next tick
                job = next(job for job in plant.snapshot().jobs if job.state == "queued")
                self.act(plant, "cancel_job", job=job.id)
            if tick == 12:
                for job in held:
                    self.act(plant, "release_job", job=job)
            plant.tick()
            totals.append(plant.last_tick)
            families.append(plant.last_families)
            machines.append(plant.last_machines)
        snapshot = plant.snapshot()
        conn = sqlite3.connect(self.path)
        self.addCleanup(conn.close)
        conn.row_factory = sqlite3.Row

        def table(name):
            return [dict(row) for row in conn.execute(f"SELECT * FROM {name} ORDER BY rowid")]

        def by_tick(sql):
            """A query's (tick, value) rows as a value for each tick from 0 to 19 (0 if none)."""
            found = {row[0]: row[1] for row in conn.execute(sql)}
            return [found.get(tick, 0) for tick in range(TICKS)]

        # ticks, family_ticks and machine_ticks hold the plant's own figures, tick by tick.
        self.assertEqual(table("ticks"), totals)
        self.assertEqual(table("family_ticks"), [
            {"tick": t, "family": f.name, "kind": f.kind, "machine_group": f.group}
            | families[t][f.name] for t in range(TICKS) for f in self.config.families
        ])  # fmt: skip
        self.assertEqual(table("machine_ticks"), [
            {"tick": t, "machine": m.name, "machine_group": m.group, "rate": m.rate}
            | machines[t][m.name] for t in range(TICKS) for m in self.config.machines
        ])  # fmt: skip

        # The rows per family, machine, order and job add up to each tick's totals.
        for key, sql in SUMS.items():
            with self.subTest(key=key):
                own = [tick[key] for tick in totals]
                for found, expected in zip(by_tick(sql), own, strict=True):
                    self.assertAlmostEqual(found, expected, delta=0.011)  # money to the cent
        ordered = [sum(family["units_ordered"] for family in tick.values()) for tick in families]
        self.assertEqual(by_tick("SELECT placed_at, SUM(qty) FROM orders GROUP BY placed_at"),
                         ordered)  # fmt: skip
        self.assertEqual(by_tick("SELECT cancelled_at, COUNT(*) FROM jobs GROUP BY cancelled_at"),
                         [int(tick == 5) for tick in range(TICKS)])  # fmt: skip
        happened = {key: sum(tick[key] for tick in totals) for key in totals[0]}
        for key in ("orders_shipped", "orders_shipped_late", "orders_cancelled", "units_lost",
                    "holding_cost", "breakdowns", "repairs", "penalties"):  # fmt: skip
            self.assertGreater(happened[key], 0, key)

        # What is still open matches the plant's state.
        orders = table("orders")
        self.assertEqual({row["id"] for row in orders if row["status"] == "open"},
                         {order.id for order in snapshot.orders})  # fmt: skip
        open_at_end = sum(row["status"] == "open" and row["placed_at"] < TICKS for row in orders)
        self.assertEqual(sum(f["open_orders"] for f in families[-1].values()), open_at_end)
        live = {row["id"]: row["status"] for row in table("jobs")
                if row["status"] not in ("finished", "cancelled")}  # fmt: skip
        self.assertEqual(live, {job.id: job.state for job in snapshot.jobs})
        waiting = sum(state != "running" for state in live.values())
        self.assertEqual(waiting, totals[-1]["jobs_queued"])


class TestFailedWrite(HistoryTest):
    def run_plant(self, path, fail_at=None):
        """Five ticks of the small plant, seed 0, with the write of tick `fail_at` failing."""
        history = History(path)
        plant = EmulatedPlant(self.config, seed=0, history=history)
        for tick in range(5):
            queue_new_orders(plant)
            if tick != fail_at:
                plant.tick()
                continue
            disk_error = sqlite3.OperationalError("disk I/O error")
            with (
                mock.patch.object(history_module, "connection", side_effect=disk_error),
                self.assertLogs("digital_factory.plant.history", "ERROR"),
            ):
                plant.tick()
        with closing(sqlite3.connect(path)) as conn:
            rows = {t: conn.execute(f"SELECT * FROM {t} ORDER BY id").fetchall()
                    for t in ("orders", "jobs")}  # fmt: skip
        return history.failed_writes, rows

    def test_a_failed_writes_order_and_job_rows_go_out_with_the_next_tick(self):
        failed, rows = self.run_plant(self.path, fail_at=2)
        clean, expected = self.run_plant(os.path.join(self.folder, "clean.db"))
        self.assertEqual((failed, clean), (1, 0))
        self.assertGreater(len(expected["orders"]), 0)
        self.assertEqual(rows, expected)


if __name__ == "__main__":
    unittest.main()
