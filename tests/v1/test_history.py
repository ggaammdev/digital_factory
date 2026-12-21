"""Tests for the plant's SQLite history and its schema version."""

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing

from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.history import SCHEMA_VERSION, History, schema_version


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


class TestHistory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.path = os.path.join(tmp.name, "factory.db")

    def test_a_new_file_gets_the_tables_and_the_schema_version(self):
        History(self.path)

        self.assertEqual(schema_version(self.path), SCHEMA_VERSION)
        self.assertEqual(
            tables(self.path),
            {
                "factory_history",
                "job_history",
                "sales_history",
                "product_history",
                "machine_history",
                "run_info",
            },
        )

    def test_a_file_of_another_version_is_renamed_and_a_new_one_started(self):
        make_db(self.path, 0)

        History(self.path)

        backup = self.path + ".bak-0"
        self.assertEqual(tables(backup), {"old_data"})  # the old file, unchanged
        self.assertEqual(schema_version(self.path), SCHEMA_VERSION)
        self.assertNotIn("old_data", tables(self.path))

    def test_an_earlier_backup_is_never_overwritten(self):
        make_db(self.path + ".bak-0", 0)
        make_db(self.path, 0)

        History(self.path)

        self.assertEqual(
            sorted(os.listdir(self.dir)), ["factory.db", "factory.db.bak-0", "factory.db.bak-0-1"]
        )

    def test_a_plant_stores_what_defines_its_run_in_run_info(self):
        history = History(self.path)

        EmulatedPlant(seed=42, history=history)

        info = history.run_info()
        self.assertEqual((info["seed"], info["config"]), ("42", "simple"))
        self.assertRegex(info["started_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
        self.assertEqual((info["starting_cash"], info["capacity"]), ("5000.0", "30"))
        self.assertEqual(SCHEMA_VERSION, 4)

    def test_a_plant_without_a_history_writes_nothing(self):
        cwd = os.getcwd()
        os.chdir(self.dir)
        self.addCleanup(os.chdir, cwd)
        plant = EmulatedPlant()

        plant.tick()

        self.assertEqual(os.listdir(self.dir), [])


if __name__ == "__main__":
    unittest.main()
