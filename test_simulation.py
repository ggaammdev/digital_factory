"""Tests for the factory simulation: the state engine reached through the AFM tools."""

import json
import os
import sqlite3
import tempfile
import unittest

from state_engine import FactoryState
from tools import AFMTools


class TestFactorySystem(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db_path = os.path.join(tmp.name, "factory.db")
        self.state = FactoryState(db_path=self.db_path)
        self.tools = AFMTools(self.state)

    def query(self, sql):
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(sql).fetchall()
        finally:
            conn.close()

    def test_initial_state(self):
        self.assertEqual(self.state.cash_balance, 1000.0)
        self.assertEqual(self.state.inventory, 0)
        self.assertEqual(self.state.machine_health, 100.0)
        self.assertEqual(self.state.current_shift, "DAY")
        self.assertEqual(self.state.factory_clock, 0)
        self.assertEqual(
            self.tools.get_status(),
            "Tick: 0 | Shift: DAY | Cash: $1000.00 | Inventory: 0 | "
            "Health: 100.0% | Active Jobs: 0",
        )

    def test_start_job_charges_up_front_and_wears_the_machine(self):
        result = self.tools.start_job("ORDER_1", 10)

        self.assertEqual(result, "Job ORDER_1 started. Cost: $500. Est. Duration: 5 ticks.")
        self.assertEqual(self.state.cash_balance, 500.0)  # 1000 - 10 * $50
        self.assertEqual(self.state.machine_health, 95.0)  # day shift wear: 5
        self.assertEqual(len(self.state.active_jobs), 1)
        self.assertEqual(self.state.inventory, 0)  # nothing produced yet

    def test_start_job_without_enough_cash_changes_nothing(self):
        result = self.tools.start_job("ORDER_BIG", 21)  # needs $1050

        self.assertEqual(result, "Insufficient funds to start job.")
        self.assertEqual(self.state.cash_balance, 1000.0)
        self.assertEqual(self.state.machine_health, 100.0)
        self.assertEqual(self.state.active_jobs, [])

    def test_start_job_on_a_broken_machine_is_refused(self):
        self.state.machine_health = 0.0

        result = self.tools.start_job("ORDER_1", 1)

        self.assertEqual(result, "Machine broken. Cannot start job.")
        self.assertEqual(self.state.cash_balance, 1000.0)
        self.assertEqual(self.state.active_jobs, [])

    def test_change_shift_toggles_between_day_and_night(self):
        self.assertEqual(self.tools.change_shift(), "Shift changed to NIGHT.")
        self.assertEqual(self.state.current_shift, "NIGHT")

        self.assertEqual(self.tools.change_shift(), "Shift changed to DAY.")
        self.assertEqual(self.state.current_shift, "DAY")

    def test_night_shift_wears_the_machine_more(self):
        self.tools.change_shift()

        self.tools.start_job("ORDER_NIGHT", 10)

        self.assertEqual(self.state.machine_health, 92.0)  # night shift wear: 8

    def test_repair_machine(self):
        self.state.machine_health = 50.0

        result = self.tools.repair_machine()

        self.assertEqual(result, "Machine repaired. Cost: $200. Health: 100%.")
        self.assertEqual(self.state.machine_health, 100.0)
        self.assertEqual(self.state.cash_balance, 800.0)

    def test_repair_without_enough_cash_changes_nothing(self):
        self.state.machine_health = 50.0
        self.state.cash_balance = 199.0

        result = self.tools.repair_machine()

        self.assertEqual(result, "Insufficient funds for repair.")
        self.assertEqual(self.state.machine_health, 50.0)
        self.assertEqual(self.state.cash_balance, 199.0)

    def test_cancel_job_removes_it_without_a_refund(self):
        self.tools.start_job("ORDER_1", 10)

        result = self.tools.cancel_job("ORDER_1")

        self.assertEqual(result, "Job ORDER_1 cancelled.")
        self.assertEqual(self.state.active_jobs, [])
        self.assertEqual(self.state.cash_balance, 500.0)

    def test_cancel_unknown_job(self):
        self.assertEqual(self.tools.cancel_job("NON_EXISTENT"), "Job not found.")

    def test_job_completes_on_its_fifth_tick_and_is_sold(self):
        self.tools.start_job("ORDER_1", 10)

        for _ in range(4):
            self.state.tick()

        self.assertEqual(len(self.state.active_jobs), 1)
        self.assertEqual(self.state.inventory, 0)
        self.assertEqual(self.state.cash_balance, 500.0)

        self.state.tick()

        self.assertEqual(self.state.factory_clock, 5)
        self.assertEqual(self.state.active_jobs, [])
        self.assertEqual(self.state.inventory, 10)
        # 10 units sold at the market price, which stays within $125-$175.
        self.assertGreaterEqual(self.state.cash_balance, 500.0 + 10 * 125)
        self.assertLessEqual(self.state.cash_balance, 500.0 + 10 * 175)

    def test_cancelled_job_never_pays_out(self):
        self.tools.start_job("ORDER_1", 10)
        self.tools.cancel_job("ORDER_1")

        for _ in range(6):
            self.state.tick()

        self.assertEqual(self.state.inventory, 0)
        self.assertEqual(self.state.cash_balance, 500.0)

    def test_market_forecast_covers_the_next_five_ticks(self):
        self.state.tick()
        self.state.tick()

        forecast = self.tools.get_market_forecast()

        self.assertEqual(list(forecast), ["3", "4", "5", "6", "7"])
        for entry in forecast.values():
            self.assertGreaterEqual(entry["demand"], 1)
            self.assertGreaterEqual(entry["price"], 125)
            self.assertLessEqual(entry["price"], 175)
        json.dumps(forecast)  # must be serializable to reach the model

    def test_financials(self):
        self.tools.start_job("ORDER_1", 4)

        self.assertEqual(
            self.tools.get_financials(),
            {"Cash Balance": 800.0, "Unit Cost": 50, "Unit Revenue (Est)": 150.0},
        )

    def test_log_issue(self):
        self.assertEqual(self.tools.log_issue("ACCESS_DENIED", "Cannot refund"), "LOGGED")

    def test_each_tick_is_logged_to_the_history_table(self):
        self.tools.start_job("ORDER_1", 10)
        self.state.tick()
        self.state.tick()

        self.assertEqual(
            self.query("SELECT * FROM factory_history ORDER BY tick"),
            [(1, 500.0, 0, 95.0, 1, "DAY"), (2, 500.0, 0, 95.0, 1, "DAY")],
        )

    def test_job_lifecycle_is_logged_to_the_job_table(self):
        self.tools.start_job("ORDER_DONE", 2)
        self.tools.start_job("ORDER_GONE", 2)
        self.tools.cancel_job("ORDER_GONE")
        for _ in range(5):
            self.state.tick()

        rows = dict(self.query("SELECT job_id, status FROM job_history"))
        self.assertEqual(rows, {"ORDER_DONE": "COMPLETED", "ORDER_GONE": "CANCELLED"})
        ((revenue, cost),) = self.query(
            "SELECT revenue, cost FROM job_history WHERE job_id = 'ORDER_DONE'"
        )
        self.assertEqual(cost, 100.0)
        self.assertGreaterEqual(revenue, 2 * 125)

    def test_a_new_run_on_the_same_database_overwrites_earlier_ticks(self):
        self.state.tick()

        restarted = FactoryState(db_path=self.db_path)
        restarted.cash_balance = 42.0
        restarted.tick()

        self.assertEqual(
            self.query("SELECT tick, cash_balance FROM factory_history"), [(1, 42.0)]
        )


if __name__ == "__main__":
    unittest.main()
