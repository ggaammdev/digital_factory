"""Tests for the factory simulation: the state engine reached through the plant tools."""

import json
import os
import random
import re
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from digital_factory.agent.control import SYSTEM_INSTRUCTION_PATH
from digital_factory.agent.tools import PlantTools
from digital_factory.plant.emulated import FactoryState


class TestFactorySystem(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db_path = os.path.join(tmp.name, "factory.db")
        self.state = FactoryState(db_path=self.db_path)
        self.tools = PlantTools(self.state)

    def query(self, sql):
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(sql).fetchall()
        finally:
            conn.close()

    def market(self, demand, price):
        """Fix the market at this demand and price for the ticks that follow."""
        patcher = patch.object(self.state, "_market", lambda tick: {"demand": demand, "price": price})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_initial_state(self):
        self.assertEqual(self.state.cash_balance, 5000.0)
        self.assertEqual(self.state.inventory, 0)
        self.assertEqual(self.state.machine_health, 100.0)
        self.assertEqual(self.state.current_shift, "DAY")
        self.assertEqual(self.state.factory_clock, 0)
        self.assertEqual(
            self.tools.get_status(),
            "Tick: 0 | Shift: DAY | Cash: $5000.00 | Stock: 0 units unsold | "
            "In production: 0 of 30 units | Health: 100% | Active Jobs: 0",
        )

    def test_start_job_charges_materials_up_front_and_wears_the_machine_per_unit(self):
        result = self.tools.start_job("ORDER_1", 10)

        self.assertEqual(result, "Job ORDER_1 started. Cost: $500. Est. Duration: 5 ticks.")
        self.assertEqual(self.state.cash_balance, 4500.0)  # 5000 - 10 * $50
        self.assertEqual(self.state.machine_health, 90.0)  # day shift: 1 point per unit
        self.assertEqual(self.state.units_in_production(), 10)
        self.assertEqual(self.state.inventory, 0)  # nothing finished yet

    def test_the_line_holds_at_most_30_units_in_production(self):
        self.tools.start_job("ORDER_1", 20)

        result = self.tools.start_job("ORDER_2", 11)

        self.assertEqual(
            result,
            "Not enough line capacity: 20 of 30 units are already in production, "
            "so at most 10 more can start now.",
        )
        self.assertEqual(self.state.cash_balance, 4000.0)
        self.assertEqual(self.tools.start_job("ORDER_2", 10)[:19], "Job ORDER_2 started")
        self.assertEqual(self.state.units_in_production(), 30)

    def test_capacity_frees_up_when_a_job_finishes(self):
        self.tools.start_job("ORDER_1", 30)
        for _ in range(5):
            self.state.tick()

        self.assertEqual(self.state.units_in_production(), 0)
        self.assertIn("started", self.tools.start_job("ORDER_2", 30))

    def test_start_job_without_enough_cash_changes_nothing(self):
        self.state.cash_balance = 1000.0

        result = self.tools.start_job("ORDER_BIG", 21)  # needs $1050

        self.assertEqual(result, "Insufficient funds to start job.")
        self.assertEqual(self.state.cash_balance, 1000.0)
        self.assertEqual(self.state.machine_health, 100.0)
        self.assertEqual(self.state.active_jobs, [])

    def test_quantity_must_be_positive(self):
        self.assertEqual(self.tools.start_job("ORDER_0", 0), "Quantity must be at least 1.")
        self.assertEqual(self.state.active_jobs, [])

    def test_start_job_on_a_broken_machine_is_refused(self):
        self.state.machine_health = 0.0

        result = self.tools.start_job("ORDER_1", 1)

        self.assertEqual(result, "Machine broken. Cannot start job.")
        self.assertEqual(self.state.cash_balance, 5000.0)
        self.assertEqual(self.state.active_jobs, [])

    def test_a_job_that_would_wear_the_machine_out_is_refused(self):
        self.state.machine_health = 12.0

        result = self.tools.start_job("ORDER_1", 15)

        self.assertEqual(
            result,
            "Machine health too low: 15 units would wear it by 15 points and it has 12 left. "
            "Repair it or start fewer units.",
        )
        self.assertEqual(self.state.active_jobs, [])
        self.assertIn("started", self.tools.start_job("ORDER_1", 12))
        self.assertEqual(self.state.machine_health, 0.0)

    def test_change_shift_toggles_between_day_and_night(self):
        self.assertEqual(self.tools.change_shift(), "Shift changed to NIGHT.")
        self.assertEqual(self.state.current_shift, "NIGHT")

        self.assertEqual(self.tools.change_shift(), "Shift changed to DAY.")
        self.assertEqual(self.state.current_shift, "DAY")

    def test_night_shift_wears_the_machine_more(self):
        self.tools.change_shift()

        self.tools.start_job("ORDER_NIGHT", 10)

        self.assertEqual(self.state.machine_health, 84.0)  # night shift: 1.6 points per unit

    def test_repair_machine(self):
        self.state.machine_health = 50.0

        result = self.tools.repair_machine()

        self.assertEqual(result, "Machine repaired. Cost: $200. Health: 100%.")
        self.assertEqual(self.state.machine_health, 100.0)
        self.assertEqual(self.state.cash_balance, 4800.0)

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
        self.assertEqual(self.state.cash_balance, 4500.0)

    def test_cancel_unknown_job(self):
        self.assertEqual(self.tools.cancel_job("NON_EXISTENT"), "Job not found.")

    def test_running_costs_are_paid_every_tick_even_when_idle(self):
        self.market(demand=5, price=150.0)

        self.state.tick()
        self.state.tick()

        self.assertEqual(self.state.cash_balance, 5000.0 - 2 * 300)
        self.assertIn("Last tick: sold 0 of 5 wanted at $150.00 ($0.00); costs $300.00",
                      self.tools.get_status())

    def test_cash_can_fall_below_zero(self):
        self.state.cash_balance = 100.0
        self.market(demand=5, price=150.0)

        self.state.tick()

        self.assertEqual(self.state.cash_balance, -200.0)

    def test_finished_units_go_into_stock_on_the_fifth_tick_and_sell_up_to_demand(self):
        self.market(demand=4, price=150.0)
        self.tools.start_job("ORDER_1", 10)

        for _ in range(4):
            self.state.tick()
        self.assertEqual(self.state.units_in_production(), 10)
        self.assertEqual(self.state.inventory, 0)
        self.assertEqual(self.state.cash_balance, 4500.0 - 4 * 300)

        self.state.tick()

        # 10 units finished, 4 sold at $150, 6 left in stock at $2 each.
        self.assertEqual(self.state.factory_clock, 5)
        self.assertEqual(self.state.active_jobs, [])
        self.assertEqual(self.state.inventory, 6)
        self.assertEqual(self.state.cash_balance, 3300.0 + 4 * 150 - 300 - 6 * 2)
        self.assertEqual(
            self.state.last_tick,
            {"tick": 5, "demand": 4, "price": 150.0, "units_sold": 4, "revenue": 600.0,
             "running_cost": 300, "holding_cost": 12},
        )

        self.state.tick()  # the rest of the stock sells as demand allows
        self.assertEqual(self.state.inventory, 2)

    def test_demand_beyond_the_stock_is_lost(self):
        self.market(demand=7, price=160.0)
        self.state.inventory = 3

        self.state.tick()

        self.assertEqual(self.state.inventory, 0)
        self.assertEqual(self.state.last_tick["units_sold"], 3)
        self.assertEqual(self.state.cash_balance, 5000.0 + 3 * 160 - 300)

    def test_cancelled_job_never_reaches_stock(self):
        self.tools.start_job("ORDER_1", 10)
        self.tools.cancel_job("ORDER_1")

        for _ in range(6):
            self.state.tick()

        self.assertEqual(self.state.inventory, 0)
        self.assertEqual(self.state.cash_balance, 4500.0 - 6 * 300)

    def test_market_forecast_covers_the_next_eight_ticks(self):
        self.state.tick()
        self.state.tick()

        forecast = self.tools.get_market_forecast()

        self.assertEqual(list(forecast), [str(t) for t in range(3, 11)])
        for entry in forecast.values():
            self.assertTrue(1 <= entry["demand"] <= 7)
            self.assertTrue(125 <= entry["price"] <= 175)
        json.dumps(forecast)  # must be serializable to reach the model

    def test_market_follows_a_daily_cycle(self):
        random.seed(0)
        peak = [self.state._market(6) for _ in range(50)]  # sin peaks at tick 6 of 24
        trough = [self.state._market(18) for _ in range(50)]

        self.assertTrue(all(5 <= m["demand"] <= 7 for m in peak))
        self.assertTrue(all(1 <= m["demand"] <= 3 for m in trough))
        self.assertTrue(all(m["price"] >= 165 for m in peak))
        self.assertTrue(all(m["price"] <= 135 for m in trough))

    def test_financials(self):
        self.tools.start_job("ORDER_1", 4)

        self.assertEqual(
            self.tools.get_financials(),
            {
                "Cash Balance": 4800.0,
                "Unit Cost": 50,
                "Typical Unit Price": 150.0,
                "Running Cost per Tick": 300,
                "Holding Cost per Unsold Unit per Tick": 2,
                "Repair Cost": 200,
                "Line Capacity (units in production at once)": 30,
                "Units in Production": 4,
            },
        )

    def test_log_issue(self):
        self.assertEqual(self.tools.log_issue("ACCESS_DENIED", "Cannot refund"), "LOGGED")

    def test_each_tick_is_logged_to_the_history_and_sales_tables(self):
        self.market(demand=4, price=150.0)
        self.tools.start_job("ORDER_1", 10)
        self.state.tick()
        self.state.tick()

        self.assertEqual(
            self.query("SELECT * FROM factory_history ORDER BY tick"),
            [(1, 4200.0, 0, 90.0, 1, "DAY"), (2, 3900.0, 0, 90.0, 1, "DAY")],
        )
        self.assertEqual(
            self.query("SELECT * FROM sales_history ORDER BY tick"),
            [(1, 4, 150.0, 0, 0.0, 300.0, 0.0), (2, 4, 150.0, 0, 0.0, 300.0, 0.0)],
        )

    def test_job_lifecycle_is_logged_to_the_job_table(self):
        self.tools.start_job("ORDER_DONE", 2)
        self.tools.start_job("ORDER_GONE", 2)
        self.tools.cancel_job("ORDER_GONE")
        for _ in range(5):
            self.state.tick()

        rows = dict(self.query("SELECT job_id, status FROM job_history"))
        self.assertEqual(rows, {"ORDER_DONE": "COMPLETED", "ORDER_GONE": "CANCELLED"})
        ((cost,),) = self.query("SELECT cost FROM job_history WHERE job_id = 'ORDER_DONE'")
        self.assertEqual(cost, 100.0)

    def test_a_new_run_on_the_same_database_overwrites_earlier_ticks(self):
        self.state.tick()

        restarted = FactoryState(db_path=self.db_path)
        restarted.cash_balance = 42.0
        restarted.tick()

        self.assertEqual(
            self.query("SELECT tick, cash_balance FROM factory_history"), [(1, 42.0 - 300)]
        )


class TestDescriptionsMatchTheEngine(unittest.TestCase):
    """The rules Claude reads must state the numbers the engine uses."""

    def setUp(self):
        self.instruction = open(SYSTEM_INSTRUCTION_PATH).read()
        self.docs = " ".join(
            " ".join(getattr(PlantTools, name).__doc__.split())
            for name in ("start_job", "change_shift", "get_market_forecast")
        )

    def test_system_instruction_states_the_engine_numbers(self):
        s = FactoryState
        for fact in (
            f"${s.UNIT_COST} per unit",
            f"{s.JOB_DURATION} ticks later",
            f"at most {s.LINE_CAPACITY} units in production",
            f"${s.HOLDING_COST} per unit per tick",
            f"${s.RUNNING_COST} per tick",
            f"next {s.FORECAST_HORIZON} ticks",
            f"cycle of {s.CYCLE_TICKS} ticks",
            f"{s.WEAR_PER_UNIT['DAY']:g} health point on the day shift, "
            f"{s.WEAR_PER_UNIT['NIGHT']:g} on the night shift",
            f"repair costs ${s.REPAIR_COST}",
        ):
            self.assertIn(fact, self.instruction)

    def test_tool_descriptions_state_the_engine_numbers(self):
        s = FactoryState
        for fact in (
            f"${s.UNIT_COST} per unit",
            f"{s.JOB_DURATION} ticks later",
            f"at most {s.LINE_CAPACITY} units",
            f"{s.WEAR_PER_UNIT['NIGHT']:g} health points instead of {s.WEAR_PER_UNIT['DAY']:g}",
            f"next {s.FORECAST_HORIZON} ticks",
        ):
            self.assertIn(fact, self.docs)

    def test_stated_demand_and_price_ranges_hold(self):
        s = FactoryState
        low, high = map(int, re.search(r"demand between about (\d+) and (\d+)", self.instruction).groups())
        self.assertEqual((low, high), (s.BASE_DEMAND - s.DEMAND_SWING - 1, s.BASE_DEMAND + s.DEMAND_SWING + 1))
        low, high = map(int, re.search(r"between \$(\d+) and \$(\d+)", self.instruction).groups())
        self.assertEqual((low, high), (s.BASE_PRICE - s.PRICE_SWING - 5, s.BASE_PRICE + s.PRICE_SWING + 5))


if __name__ == "__main__":
    unittest.main()
