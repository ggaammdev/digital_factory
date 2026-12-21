"""Tests for the factory simulation: the emulated plant, through its interface and the tools."""

import json
import os
import re
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from digital_factory.v1.agent.control import load_system_instruction
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.plant.config import DEFAULT_CONFIG_PATH, load
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.history import History
from digital_factory.v1.plant.interface import (
    Action,
    ActionResult,
    JobView,
    MachineView,
    MarketPoint,
)


class TestFactorySystem(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db_path = os.path.join(tmp.name, "factory.db")
        self.state = EmulatedPlant(history=History(self.db_path))
        self.tools = PlantTools(self.state)

    def query(self, sql):
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(sql).fetchall()
        finally:
            conn.close()

    def market(self, demand, price):
        """Fix the market at this demand and price for the ticks that follow."""
        point = MarketPoint(demand, price)
        patcher = patch.object(self.state, "_market", lambda product, tick: point)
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
        self.assertIn(
            "Last tick: sold 0 of 5 wanted at $150.00 ($0.00); costs $300.00",
            self.tools.get_status(),
        )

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
            {
                "tick": 5,
                "demand": 4,
                "price": 150.0,
                "units_sold": 4,
                "revenue": 600.0,
                "running_cost": 300,
                "holding_cost": 12,
                "units_finished": 10,
                "repairs": 0,
                "repair_cost": 0,
            },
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
        plants = [EmulatedPlant(seed=seed) for seed in range(50)]
        unit = self.state.product
        peak = [p._market(unit, 6) for p in plants]  # sin peaks at tick 6 of 24
        trough = [p._market(unit, 18) for p in plants]

        self.assertTrue(all(5 <= m.demand <= 7 for m in peak))
        self.assertTrue(all(1 <= m.demand <= 3 for m in trough))
        self.assertTrue(all(m.price >= 165 for m in peak))
        self.assertTrue(all(m.price <= 135 for m in trough))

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
        self.tools.repair_machine()  # logged with the tick that follows it
        self.state.tick()

        self.assertEqual(
            self.query("SELECT * FROM factory_history ORDER BY tick"),
            [(1, 4200.0, 0, 90.0, 1, "DAY", 10), (2, 3700.0, 0, 100.0, 1, "DAY", 10)],
        )
        self.assertEqual(
            self.query("SELECT * FROM sales_history ORDER BY tick"),
            [
                (1, 4, 150.0, 0, 0.0, 300.0, 0.0, 0, 0, 0.0),
                (2, 4, 150.0, 0, 0.0, 300.0, 0.0, 0, 1, 200.0),
            ],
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

        restarted = EmulatedPlant(history=History(self.db_path))
        restarted.cash_balance = 42.0
        restarted.tick()

        self.assertEqual(
            self.query("SELECT tick, cash_balance FROM factory_history"), [(1, 42.0 - 300)]
        )


class TestPlantInterface(unittest.TestCase):
    """The emulated plant through `Plant`: actions, snapshots and forecasts."""

    def setUp(self):
        self.plant = EmulatedPlant()

    def test_apply_says_whether_the_plant_performed_or_refused_an_action(self):
        start = Action("start_job", {"order_id": "ORDER_1", "qty": 4})
        self.assertEqual(
            self.plant.apply(start),
            ActionResult(True, "Job ORDER_1 started. Cost: $200. Est. Duration: 5 ticks."),
        )
        self.assertEqual(
            self.plant.apply(Action("start_job", {"order_id": "ORDER_2", "qty": 0})),
            ActionResult(False, "Quantity must be at least 1."),
        )
        self.assertEqual(
            self.plant.apply(Action("change_shift", {"shift": "NIGHT"})),
            ActionResult(True, "Shift changed to NIGHT."),
        )
        self.assertFalse(self.plant.apply(Action("cancel_job", {"order_id": "NONE"})).ok)
        self.assertEqual(
            self.plant.apply(Action("sell_everything")),
            ActionResult(False, "Unknown action: sell_everything."),
        )

    def test_snapshot_shows_the_state_of_the_line_its_jobs_and_stock(self):
        self.plant.apply(Action("start_job", {"order_id": "ORDER_1", "qty": 4}))
        self.plant.inventory = 3
        self.plant.tick()

        snapshot = self.plant.snapshot()

        self.assertEqual(snapshot.tick, 1)
        self.assertEqual(snapshot.shift, "DAY")
        self.assertEqual(snapshot.cash, self.plant.cash_balance)
        self.assertEqual(snapshot.stock, {"unit": self.plant.inventory})
        self.assertEqual(
            snapshot.machines,
            (MachineView("line", 96.0, 4, 30, broken=False, current_product="unit"),),
        )
        self.assertEqual(snapshot.jobs, (JobView("ORDER_1", "unit", "line", 4, 4, 200),))
        self.assertEqual(snapshot.last_tick, self.plant.last_tick)

    def test_forecast_gives_a_market_point_per_tick_and_product(self):
        self.plant.tick()

        forecast = self.plant.forecast()

        self.assertEqual(list(forecast), list(range(2, 10)))
        for points in forecast.values():
            self.assertEqual(list(points), ["unit"])
            self.assertIsInstance(points["unit"], MarketPoint)

    def test_the_simple_config_is_the_default(self):
        self.assertEqual(self.plant.config, load(DEFAULT_CONFIG_PATH))
        self.assertEqual(self.plant.config.name, "simple")
        self.assertTrue(self.plant.applies_actions)


class TestSeed(unittest.TestCase):
    """A seed fixes everything random about a plant, whatever anyone asks it."""

    def market_series(self, seed, ask_forecast=False, ticks=72):
        """The demand and price of each tick, asking for the forecast between ticks if told to."""
        plant = EmulatedPlant(seed=seed)
        series = []
        for _ in range(ticks):
            if ask_forecast:
                plant.forecast()
                plant.forecast()
            plant.tick()
            series.append((plant.last_tick["demand"], plant.last_tick["price"]))
        return series

    def test_the_same_seed_gives_the_same_market_whether_or_not_anyone_asks_for_a_forecast(self):
        self.assertEqual(self.market_series(7), self.market_series(7, ask_forecast=True))

    def test_asking_for_the_forecast_twice_in_a_tick_gives_the_same_numbers(self):
        plant = EmulatedPlant(seed=7)
        plant.tick()

        self.assertEqual(plant.forecast(), plant.forecast())

    def test_two_seeds_give_different_markets(self):
        self.assertNotEqual(self.market_series(7), self.market_series(8))

    def test_the_stated_demand_and_price_ranges_hold_for_the_market_and_the_forecast(self):
        d = load(DEFAULT_CONFIG_PATH).products[0].demand
        spread = d.price_swing + d.price_noise
        for seed in range(3):
            plant = EmulatedPlant(seed=seed)
            points = []
            for _ in range(72):
                points += [tick["unit"] for tick in plant.forecast().values()]
                plant.tick()
                points.append(MarketPoint(plant.last_tick["demand"], plant.last_tick["price"]))
            for point in points:
                self.assertTrue(
                    d.base - d.swing - d.noise <= point.demand <= d.base + d.swing + d.noise
                )
                self.assertTrue(d.base_price - spread <= point.price <= d.base_price + spread)

    def test_without_a_seed_the_plant_takes_one_from_os_urandom_and_keeps_it(self):
        with patch("os.urandom", return_value=bytes([0, 0, 1, 2])):
            plant = EmulatedPlant()

        self.assertEqual(plant.seed, 258)


class TestDescriptionsMatchTheConfig(unittest.TestCase):
    """The rules Claude reads must state the numbers of the plant's config."""

    def setUp(self):
        plant = EmulatedPlant()
        self.config = plant.config
        self.product, self.machine = self.config.products[0], self.config.machines[0]
        self.instruction = load_system_instruction(plant)
        self.docs = " ".join(" ".join(d.split()) for d in PlantTools(plant).descriptions.values())

    def test_system_instruction_states_the_config_numbers(self):
        c, p, m = self.config, self.product, self.machine
        for fact in (
            f"${p.unit_cost:g} per unit",
            f"{p.job_duration} ticks later",
            f"at most {m.capacity} units in production",
            f"${p.holding_cost_per_tick:g} per unit per tick",
            f"${c.running_cost_per_tick:g} per tick",
            f"next {c.forecast_horizon} ticks",
            f"cycle of {p.demand.cycle_ticks} ticks",
            f"{m.wear_per_unit['DAY']:g} health point on the day shift, "
            f"{m.wear_per_unit['NIGHT']:g} on the night shift",
            f"repair costs ${m.repair_cost:g}",
        ):
            self.assertIn(fact, self.instruction)
        self.assertNotIn("{rules}", self.instruction)

    def test_tool_descriptions_state_the_config_numbers(self):
        c, p, m = self.config, self.product, self.machine
        for fact in (
            f"${p.unit_cost:g} per unit",
            f"{p.job_duration} ticks later",
            f"at most {m.capacity} units",
            f"{m.wear_per_unit['NIGHT']:g} health points instead of {m.wear_per_unit['DAY']:g}",
            f"next {c.forecast_horizon} ticks",
            f"(${m.repair_cost:g} cost)",
        ):
            self.assertIn(fact, self.docs)

    def test_stated_demand_and_price_ranges_hold(self):
        d = self.product.demand
        low, high = map(
            int, re.search(r"demand between about (\d+) and (\d+)", self.instruction).groups()
        )
        self.assertEqual((low, high), (d.base - d.swing - d.noise, d.base + d.swing + d.noise))
        low, high = map(int, re.search(r"between \$(\d+) and \$(\d+)", self.instruction).groups())
        spread = d.price_swing + d.price_noise
        self.assertEqual((low, high), (d.base_price - spread, d.base_price + spread))


if __name__ == "__main__":
    unittest.main()
