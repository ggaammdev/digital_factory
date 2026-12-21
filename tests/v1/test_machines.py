"""Tests for a plant with several machines and products, on a temporary two-machine config."""

import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from digital_factory.v1.agent.control import FactoryAgent, load_system_instruction
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.decision_log import DecisionLog
from digital_factory.v1.evaluation.metrics import compute
from digital_factory.v1.evaluation.runner import run_policy
from digital_factory.v1.plant.config import load
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.history import History
from digital_factory.v1.plant.interface import Action, MarketPoint
from digital_factory.v1.policies.rules import POLICIES
from tests.v1.test_agent import ScriptedChatModel

# M1 makes A and B and changes over in 2 ticks; M2 makes only A.
TWO_MACHINES = """
name = "two"
starting_cash = 10000.0
running_cost_per_tick = 100.0
forecast_horizon = 6

[[products]]
name = "A"
unit_cost = 10.0
job_duration = 3
holding_cost_per_tick = 1.0
[products.demand]
base = 5
swing = 2
noise = 1
base_price = 40.0
price_swing = 5.0
price_noise = 2.0
cycle_ticks = 24
phase = 0

[[products]]
name = "B"
unit_cost = 30.0
job_duration = 4
holding_cost_per_tick = 2.0
[products.demand]
base = 2
swing = 1
noise = 1
base_price = 90.0
price_swing = 10.0
price_noise = 3.0
cycle_ticks = 24
phase = 12

[[machines]]
name = "M1"
capacity = 10
repair_cost = 150.0
products = ["A", "B"]
changeover_ticks = 2
wear_per_unit = { DAY = 1.0, NIGHT = 1.5 }
breakdown = { below_health = 0, max_probability = 0.0 }

[[machines]]
name = "M2"
capacity = 6
repair_cost = 80.0
products = ["A"]
changeover_ticks = 0
wear_per_unit = { DAY = 2.0, NIGHT = 3.0 }
breakdown = { below_health = 0, max_probability = 0.0 }

[demand]
source = "synthetic"
"""


def write_two_machines(folder):
    """The two-machine, two-product config, written into `folder`; returns its path."""
    path = Path(folder) / "two.toml"
    path.write_text(TWO_MACHINES)
    return path


class TestSeveralMachinesAndProducts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = os.path.join(tmp.name, "plant.db")
        self.config = load(write_two_machines(tmp.name))
        self.plant = EmulatedPlant(self.config, seed=0, history=History(self.db))

    def start(self, order_id, qty, **names):
        return self.plant.apply(Action("start_job", {"order_id": order_id, "qty": qty, **names}))

    def market(self, points):
        """Fix each product's market at these points for the ticks that follow."""
        patcher = patch.object(self.plant, "_market", lambda product, tick: points[product.name])
        patcher.start()
        self.addCleanup(patcher.stop)

    def query(self, sql):
        with closing(sqlite3.connect(self.db)) as conn:
            return conn.execute(sql).fetchall()

    def test_capacity_is_per_machine(self):
        self.assertTrue(self.start("J1", 10, product="A", machine="M1").ok)

        refused = self.start("J2", 1, product="A", machine="M1")

        self.assertEqual(
            refused.message,
            "Not enough capacity on M1: 10 of 10 units are already in production on it, "
            "so at most 0 more can start there now.",
        )
        started = self.start("J3", 6, product="A", machine="M2")
        self.assertEqual(
            started.message, "Job J3 started: 6 A on M2. Cost: $60. Est. Duration: 3 ticks."
        )
        machines = self.plant.snapshot().machines
        self.assertEqual(
            [(m.name, m.in_production, m.capacity) for m in machines],
            [("M1", 10, 10), ("M2", 6, 6)],
        )

    def test_a_product_a_machine_cant_make_is_refused_and_names_must_be_given(self):
        refused = self.start("J1", 3, product="B", machine="M2")

        self.assertFalse(refused.ok)
        self.assertEqual(refused.message, "M2 can't make B: it makes A, and B is made on M1.")
        self.assertEqual((self.plant.cash_balance, self.plant.active_jobs), (10000.0, []))
        # With several products and machines, leaving one out is refused with the valid names.
        self.assertEqual(
            self.start("J2", 3, machine="M1").message, "Name the product: one of A, B."
        )
        self.assertEqual(
            self.start("J3", 3, product="A").message, "Name the machine: A is made on M1, M2."
        )
        self.assertEqual(
            self.plant.apply(Action("repair_machine")).message, "Name the machine: one of M1, M2."
        )
        self.assertEqual(
            self.plant.apply(Action("repair_machine", {"machine": "M2"})).message,
            "Machine M2 repaired. Cost: $80. Health: 100%.",
        )

    def test_a_changeover_adds_its_ticks(self):
        self.market({"A": MarketPoint(0, 40.0), "B": MarketPoint(0, 90.0)})  # nothing sells
        self.start("A1", 4, product="A", machine="M1")  # M1's first job: no changeover

        b = self.start("B1", 2, product="B", machine="M1")
        self.start("A2", 2, product="A", machine="M1")  # back to A: another changeover
        self.start("A3", 2, product="A", machine="M2")  # M2 makes only A

        self.assertEqual(
            b.message,
            "Job B1 started: 2 B on M1. Cost: $60. Est. Duration: 6 ticks, "
            "including a changeover of 2 ticks.",
        )
        ticks_left = {job.id: job.ticks_left for job in self.plant.snapshot().jobs}
        self.assertEqual(ticks_left, {"A1": 3, "B1": 4 + 2, "A2": 3 + 2, "A3": 3})
        for _ in range(5):
            self.plant.tick()
        self.assertEqual(self.plant.stock, {"A": 8, "B": 0})  # B1 is still in its sixth tick
        self.plant.tick()
        self.assertEqual(self.plant.stock, {"A": 8, "B": 2})
        machines = compute(self.db).machines
        self.assertEqual((machines["M1"].changeovers, machines["M2"].changeovers), (2, 0))

    def test_sales_are_per_product(self):
        self.market({"A": MarketPoint(3, 40.0), "B": MarketPoint(1, 90.0)})
        self.plant.stock.update({"A": 5, "B": 4})

        self.plant.tick()

        # A: 3 sold at $40, 2 left at $1 each; B: 1 sold at $90, 3 left at $2 each.
        self.assertEqual(self.plant.stock, {"A": 2, "B": 3})
        self.assertEqual(self.plant.cash_balance, 10000.0 + 120 + 90 - 100 - (2 + 6))
        last = self.plant.last_tick
        self.assertEqual(
            (last["demand"], last["units_sold"], last["revenue"], last["holding_cost"]),
            (4, 4, 210.0, 8.0),
        )
        self.assertEqual(
            last["products"]["B"],
            {
                "demand": 1,
                "price": 90.0,
                "units_sold": 1,
                "revenue": 90.0,
                "holding_cost": 6.0,
                "units_finished": 0,
            },
        )
        self.assertEqual(
            self.query("SELECT product, units_sold, revenue, stock FROM product_history"),
            [("A", 3, 120.0, 2), ("B", 1, 90.0, 3)],
        )
        self.assertEqual(self.query("SELECT price, units_sold FROM sales_history"), [(None, 4)])
        self.assertIn(
            "sold 3 of 3 A wanted at $40.00 ($120.00), 1 of 1 B", self.plant.status_text()
        )
        metrics = compute(self.db)
        self.assertEqual((metrics.units_sold, metrics.revenue), (4, 210.0))
        self.assertEqual(
            (metrics.products["A"].units_sold, metrics.products["B"].unsold_stock), (3, 3)
        )

    def test_the_tools_and_the_rules_cover_every_product_and_machine(self):
        tools = PlantTools(self.plant)
        llm = ScriptedChatModel(replies=[])
        agent = FactoryAgent(tools, load_system_instruction(self.plant), llm=llm)

        schemas = {tool.name: tool.args for tool in agent.lc_tools}
        self.assertEqual(list(schemas["start_job"]), ["order_id", "qty", "product", "machine"])
        self.assertEqual(list(schemas["repair_machine"]), ["machine"])
        self.assertEqual(tools.start_job("J1", 2, "B", "M1")[:23], "Job J1 started: 2 B on ")
        forecast = tools.get_market_forecast()
        self.assertEqual(list(forecast["1"]), ["A", "B"])
        json.dumps(forecast)  # must be serializable to reach the model
        financials = tools.get_financials()
        self.assertEqual(
            (list(financials["Products"]), list(financials["Machines"])), (["A", "B"], ["M1", "M2"])
        )
        for text in (tools.get_status(), agent.system_instruction, tools.descriptions["start_job"]):
            for name in ("A", "B", "M1", "M2"):
                self.assertIn(name, text)
        self.assertIn("2 ticks on M1", agent.system_instruction)

        for name, rule in POLICIES.items():
            with self.subTest(rule=name):
                plant = EmulatedPlant(self.config, seed=0)
                log_path = os.path.join(os.path.dirname(self.db), f"{name}.db")
                run_policy(plant, rule, 8, DecisionLog(log_path))
                starts = [
                    action["args"]
                    for row in DecisionLog(log_path).read()
                    for action in row["actions"]
                    if action["kind"] == "start_job"
                ]
                self.assertTrue(all({"product", "machine"} <= set(args) for args in starts))


if __name__ == "__main__":
    unittest.main()
