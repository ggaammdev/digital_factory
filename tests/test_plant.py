"""Tests for the emulated plant: orders queued as jobs, made, shipped or stocked, and the money;
changeovers, wear, breakdowns, late and cancelled orders; and what the control loop needs.

Each test builds a tiny plant whose orders are replayed from a few CSV rows,
so every number can be worked out by hand: machines M01 and M02 (group G1)
and M03 (group G2) make 5 units a tick, with no changeover, wear or
breakdowns; family F001 (G1, made to order) costs $10 a unit, sells at $30
and holds at $1 a unit a tick, with no late penalty; family F002 (G2, made to
stock) costs $5, sells at $10 and holds at $0.5. Running costs $10 a tick; a
repair costs $100. A test that needs another rule changes the config with
`dataclasses.replace`.
"""

import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from digital_factory.plant.config import (
    BreakdownConfig,
    CycleConfig,
    FamilyConfig,
    GroupConfig,
    MachineConfig,
    OrdersConfig,
    PlantConfig,
    load,
)
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.interface import Action
from digital_factory.plant.orders import csv_text

ROOT = Path(__file__).resolve().parents[1]
# A last order far ahead, so that the replayed history doesn't end during a test.
LAST_ROW = (40, "F001-002", 1, 5, 30)


def tiny_config(orders: Path, starting_cash: float = 1000.0) -> PlantConfig:
    def machine(name, group):
        return MachineConfig(name, group, 5, 0, 100.0, 0.0, BreakdownConfig(0, 0))

    flat = CycleConfig(swing=0, ticks=24, phase=0)
    made_to_order = FamilyConfig(
        "F001", "G1", "order", 2, 0.5, 0.5, 10.0, 30.0, 1.0, 1.0, (1, 10), flat,
        due_in=(2, 5), rush_share=0.0, rush_due_in=(1, 2), rush_premium=1.5,
        late_penalty=0.0, cancel_after=20,
    )  # fmt: skip
    made_to_stock = FamilyConfig(
        "F002", "G2", "stock", 1, 1.0, 1.0, 5.0, 10.0, 0.5, 1.0, (1, 10), flat, stock_cover=2
    )
    return PlantConfig(
        name="tiny",
        starting_cash=starting_cash,
        running_cost_per_tick=10.0,
        forecast_horizon=3,
        forecast_noise=0.0,
        orders=OrdersConfig("csv", orders),
        groups=(GroupConfig("G1"), GroupConfig("G2")),
        machines=(machine("M01", "G1"), machine("M02", "G1"), machine("M03", "G2")),
        families=(made_to_order, made_to_stock),
    )


def with_machine(config: PlantConfig, name: str, **changes) -> PlantConfig:
    machines = tuple(replace(m, **changes) if m.name == name else m for m in config.machines)
    return replace(config, machines=machines)


def with_family(config: PlantConfig, name: str, **changes) -> PlantConfig:
    families = tuple(replace(f, **changes) if f.name == name else f for f in config.families)
    return replace(config, families=families)


class PlantTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def plant(self, rows, starting_cash=1000.0, adapt=None):
        """A tiny plant whose orders are these (tick, sku, qty, due_in, price) rows; `adapt`,
        if given, changes its config."""
        path = self.folder / "orders.csv"
        lines = [",".join(map(str, row)) for row in [*rows, LAST_ROW]]
        path.write_text(csv_text([]) + "\n".join(lines) + "\n")
        config = tiny_config(path, starting_cash)
        return EmulatedPlant(adapt(config) if adapt else config, seed=0)

    def act(self, plant, kind, **args):
        return plant.apply(Action(kind, args))

    def queue(self, plant, machine, sku, qty, orders=(), **args):
        result = self.act(plant, "queue_job", machine=machine, sku=sku, qty=qty,
                          orders=list(orders), **args)  # fmt: skip
        self.assertTrue(result.ok, result.message)
        return result


class TestProduction(PlantTest):
    def test_an_order_is_queued_made_and_shipped_and_the_cash_follows(self):
        plant = self.plant([(0, "F001-001", 8, 3, 30), (2, "F001-001", 2, 4, 30),
                            (2, "F001-002", 3, 4, 30)])  # fmt: skip
        result = self.queue(plant, "M01", "F001-001", 10, ["O0-1"])
        self.assertEqual(
            result.message, "Job J1 queued on M01 at position 0: 10 units of F001-001 for O0-1."
        )
        (order,), (job,) = plant.snapshot().orders, plant.snapshot().jobs
        self.assertEqual((order.job, order.expected_finish), ("J1", 1))  # 10 units at 5 a tick
        self.assertEqual((job.state, job.due_at, job.expected_finish), ("queued", 3, 1))

        plant.tick()  # tick 0: J1 starts and pays $100 of materials, makes 5; $10 running
        snapshot = plant.snapshot()
        self.assertEqual((snapshot.tick, snapshot.cash), (1, 890))
        self.assertEqual((snapshot.jobs[0].state, snapshot.jobs[0].expected_finish), ("running", 1))
        self.assertEqual(
            {k: snapshot.last_tick[k] for k in ("tick", "materials_cost", "units_made")},
            {"tick": 0, "materials_cost": 100, "units_made": 5},
        )

        plant.tick()  # tick 1: J1 finishes, O0-1 ships 8 × $30, 2 units to stock: $1 each held
        last = plant.last_tick
        self.assertEqual((last["revenue"], last["holding_cost"], last["cash"]), (240, 2, 1118))
        self.assertEqual((last["orders_shipped"], last["units_in_stock"]), (1, 2))
        # Tick 2's orders: O2-1 ships at once from the 2 in stock ($60), O2-2 stays open.
        snapshot = plant.snapshot()
        self.assertEqual((snapshot.cash, dict(snapshot.stock), snapshot.jobs), (1178, {}, ()))
        self.assertEqual([(o.id, o.job, o.expected_finish) for o in snapshot.orders],
                         [("O2-2", None, None)])  # fmt: skip

        plant.tick()
        last = plant.last_tick
        self.assertEqual((last["tick"], last["orders_placed"], last["orders_shipped"]), (2, 2, 1))
        self.assertEqual((last["revenue"], last["cash"]), (60, 1168))

    def test_a_stock_order_is_filled_as_far_as_stock_goes_and_the_rest_is_lost(self):
        plant = self.plant([(1, "F002-001", 7, 0, 10)])
        result = self.queue(plant, "M03", "F002-001", 5)
        self.assertTrue(result.message.endswith("5 units of F002-001 for stock."))

        plant.tick()  # tick 0: $25 of materials, 5 units to stock, $10 running + 5 × $0.5 held
        self.assertEqual(plant.last_tick["cash"], 962.5)
        # Tick 1's order of 7 takes the 5 in stock ($50); 2 units are lost.
        snapshot = plant.snapshot()
        self.assertEqual((snapshot.cash, dict(snapshot.stock), snapshot.orders), (1012.5, {}, ()))

        plant.tick()
        last = plant.last_tick
        self.assertEqual(
            {k: last[k] for k in ("orders_shipped", "units_shipped", "units_lost", "revenue")},
            {"orders_shipped": 1, "units_shipped": 5, "units_lost": 2, "revenue": 50},
        )
        self.assertEqual(last["cash"], 1002.5)

    def test_a_job_waits_while_cash_is_short_for_its_materials(self):
        plant = self.plant([(0, "F001-001", 10, 3, 30)], starting_cash=50)
        self.queue(plant, "M01", "F001-001", 10, ["O0-1"])  # $100 of materials

        plant.tick()
        self.assertEqual((plant.last_tick["jobs_started"], plant.last_tick["units_made"]), (0, 0))
        self.assertEqual((plant.cash, plant.snapshot().jobs[0].state), (40, "queued"))

    def test_the_forecast_is_the_order_sources(self):
        plant = self.plant([(1, "F001-001", 8, 3, 30), (1, "F002-001", 4, 0, 10),
                            (3, "F001-002", 5, 3, 30)])  # fmt: skip
        self.assertEqual(
            plant.forecast(),
            {1: {"F001": 8, "F002": 4}, 2: {"F001": 0, "F002": 0}, 3: {"F001": 5, "F002": 0}},
        )


class TestScheduleChanges(PlantTest):
    def test_a_held_job_is_skipped_until_it_is_released(self):
        plant = self.plant([(0, "F001-001", 5, 3, 30), (0, "F001-002", 5, 3, 30)])
        self.queue(plant, "M01", "F001-001", 5, ["O0-1"])
        self.queue(plant, "M01", "F001-002", 5, ["O0-2"])
        self.assertEqual([j.expected_finish for j in plant.snapshot().jobs], [0, 1])

        result = self.act(plant, "hold_job", job="J1")
        self.assertEqual(result.message, "Job J1 held: M01 skips it until released.")
        snapshot = plant.snapshot()
        self.assertEqual([(j.state, j.expected_finish) for j in snapshot.jobs],
                         [("held", None), ("queued", 0)])  # fmt: skip
        self.assertEqual([o.expected_finish for o in snapshot.orders], [None, 0])

        plant.tick()  # tick 0: J2 is made instead: $50 of materials, O0-2 ships for $150
        plant.tick()  # tick 1: J1 waits, held
        self.assertEqual((plant.last_tick["units_made"], plant.cash), (0, 1080))
        self.assertEqual([o.id for o in plant.snapshot().orders], ["O0-1"])

        result = self.act(plant, "release_job", job="J1")
        self.assertEqual(result.message, "Job J1 released: M01 makes it in its turn.")
        self.assertEqual(plant.snapshot().jobs[0].expected_finish, 2)
        plant.tick()  # tick 2: J1 is made, O0-1 ships
        self.assertEqual((plant.snapshot().orders, plant.cash), ((), 1170))

    def test_a_moved_job_is_made_on_the_other_machine(self):
        plant = self.plant([(0, "F001-001", 10, 3, 30), (0, "F001-002", 5, 3, 30)])
        self.queue(plant, "M01", "F001-001", 10, ["O0-1"])
        self.queue(plant, "M01", "F001-002", 5, ["O0-2"])
        self.assertEqual([j.expected_finish for j in plant.snapshot().jobs], [1, 2])

        result = self.act(plant, "move_job", job="J2", machine="M02", position=0)
        self.assertEqual(result.message, "Job J2 moved to M02 at position 0.")
        snapshot = plant.snapshot()
        self.assertEqual([m.queue for m in snapshot.machines], [("J1",), ("J2",), ()])
        self.assertEqual([(j.machine, j.expected_finish) for j in snapshot.jobs],
                         [("M01", 1), ("M02", 0)])  # fmt: skip

        plant.tick()  # M01 starts J1 ($100), M02 makes J2 ($50) and O0-2 ships for $150
        last = plant.last_tick
        self.assertEqual((last["units_made"], last["orders_shipped"], last["cash"]), (10, 1, 990))
        self.assertEqual([o.id for o in plant.snapshot().orders], ["O0-1"])

    def test_a_cancelled_jobs_orders_are_unassigned_again(self):
        plant = self.plant([(0, "F001-001", 3, 3, 30), (0, "F001-001", 4, 5, 30)])
        result = self.queue(plant, "M01", "F001-001", 7, ["O0-1", "O0-2"])
        self.assertTrue(result.message.endswith("for O0-1 and O0-2."))

        result = self.act(plant, "cancel_job", job="J1")
        self.assertEqual(result.message, "Job J1 cancelled; O0-1 and O0-2 unassigned again.")
        snapshot = plant.snapshot()
        self.assertEqual((snapshot.jobs, snapshot.machines[0].queue, snapshot.cash), ((), (), 1000))
        self.assertEqual([(o.id, o.job) for o in snapshot.orders], [("O0-1", None), ("O0-2", None)])
        result = self.queue(plant, "M02", "F001-001", 7, ["O0-2", "O0-1"])
        self.assertTrue(result.message.startswith("Job J2 queued on M02"))

    def test_a_repair_costs_its_price(self):
        plant = self.plant([])
        result = self.act(plant, "repair_machine", machine="M01")
        self.assertEqual(result.message, "M01 repaired for $100: health 100%.")
        plant.tick()
        last = plant.last_tick
        self.assertEqual((last["repairs"], last["repair_cost"], last["cash"]), (1, 100, 890))

    def test_each_refusal_says_why_and_changes_nothing(self):
        plant = self.plant([(0, "F001-001", 5, 3, 30), (0, "F001-002", 4, 3, 30),
                            (0, "F001-001", 6, 4, 30)], starting_cash=200)  # fmt: skip
        self.queue(plant, "M01", "F001-001", 10, ["O0-1"])
        plant.tick()  # J1 starts: $100 of materials and $10 running leave $90

        queue = {"machine": "M02", "sku": "F001-001", "qty": 10}
        refusals = [
            ("cancel_job", {"job": "J9"}, "No job 'J9' is queued, held or running."),
            ("repair_machine", {"machine": "M09"}, "No machine is named 'M09'."),
            ("queue_job", {**queue, "machine": "M03", "orders": []},
             "M03 is in group G2, and F001-001 of family F001 is made in group G1, "
             "on M01 and M02."),
            ("move_job", {"job": "J1", "machine": "M02", "position": 0},
             "Job J1 is running on M01: a running job can't be moved."),
            ("cancel_job", {"job": "J1"},
             "Job J1 is running on M01: a running job can't be cancelled."),
            ("hold_job", {"job": "J1"}, "Job J1 is running on M01: only a queued job can be held."),
            ("release_job", {"job": "J1"}, "Job J1 isn't held."),
            ("queue_job", {**queue, "orders": ["O0-2"]},
             "Order O0-2 is for F001-002, not F001-001: a job makes one SKU."),
            ("queue_job", {**queue, "orders": ["O0-1"]},
             "Order O0-1 is already assigned to job J1."),
            ("queue_job", {**queue, "orders": ["O7-1"]}, "No open order is named 'O7-1'."),
            ("queue_job", {**queue, "qty": 5, "orders": ["O0-3"]},
             "5 units don't cover the 6 units its orders need: "
             "a job makes at least its orders' units."),
            ("queue_job", {**queue, "sku": "F009-001", "orders": []},
             "No SKU is named 'F009-001'."),
            ("repair_machine", {"machine": "M01"},
             "Not enough cash to repair M01: the repair costs $100 and the cash is $90."),
            ("move_job", {"job": "J1"}, "move_job needs job, machine and position; it got job."),
            ("start_job", {}, "Unknown action 'start_job': the actions are queue_job, cancel_job, "
             "move_job, hold_job, release_job and repair_machine."),
        ]  # fmt: skip
        for kind, args, message in refusals:
            result = plant.apply(Action(kind, args))
            self.assertEqual((result.ok, result.message), (False, message))

        self.queue(plant, "M02", "F001-002", 4, ["O0-2"])
        result = self.act(plant, "move_job", job="J2", machine="M03", position=0)
        self.assertEqual(
            result.message,
            "M03 is in group G2, and job J2 of family F001 is made in group G1, on M01 and M02.",
        )
        snapshot = plant.snapshot()
        self.assertEqual((snapshot.cash, [j.id for j in snapshot.jobs]), (90, ["J1", "J2"]))


class TestPlantRules(PlantTest):
    def test_a_changeover_takes_capacity_before_a_job_of_another_family(self):
        def adapt(config):  # F002 is made in G1 too, and M01 changes over in 1 tick: 5 units
            return with_machine(with_family(config, "F002", group="G1"), "M01", changeover_ticks=1)

        plant = self.plant([(0, "F001-001", 3, 3, 30)], adapt=adapt)
        self.queue(plant, "M01", "F001-001", 3, ["O0-1"])
        self.queue(plant, "M01", "F002-001", 4)
        self.queue(plant, "M01", "F002-001", 2)
        # J1: 3 units, tick 0. J2: 3 + 5 changeover + 4 = 12 units, tick 2 (tick 1 without the
        # changeover). J3, of the same family: 14 units, tick 2.
        self.assertEqual([j.expected_finish for j in plant.snapshot().jobs], [0, 2, 2])

        plant.tick()  # J1 made, O0-1 ships ($90); J2 starts ($20) and changes over with 2 units
        figures = plant.last_machines["M01"]
        self.assertEqual(
            {k: figures[k] for k in ("units_made", "changeover_units", "busy", "changing_over")},
            {"units_made": 3, "changeover_units": 2, "busy": True, "changing_over": True},
        )
        self.assertEqual((plant.last_tick["jobs_started"], plant.cash), (2, 1030))
        self.assertEqual([j.expected_finish for j in plant.snapshot().jobs], [2, 2])

        plant.tick()  # the last 3 units of changeover, then 2 units of J2
        self.assertEqual(
            (plant.last_machines["M01"]["changeover_units"], plant.last_tick["units_made"]), (3, 2)
        )
        plant.tick()  # J2's last 2 units; J3 starts ($10), with no changeover, and is made
        last = plant.last_tick
        self.assertEqual((last["units_made"], last["jobs_finished"], last["units_in_stock"]),
                         (4, 2, 6))  # fmt: skip
        self.assertEqual(last["cash"], 997)  # $10 running, 6 × $0.5 held

    def test_a_breakdown_pauses_the_running_job_until_the_repair(self):
        def adapt(config):  # 20 health points a unit; at 0 health a breakdown is sure
            breakdown = BreakdownConfig(below_health=100, max_probability=1.0)
            return with_machine(config, "M01", wear_per_unit=20.0, breakdown=breakdown)

        plant = self.plant([(0, "F001-001", 10, 5, 30)], adapt=adapt)
        self.queue(plant, "M01", "F001-001", 10, ["O0-1"])
        plant.tick()  # tick 0: 5 units ($100 of materials) wear M01 from 100 to 0
        self.assertEqual(plant.snapshot().machines[0].health, 0)

        plant.tick()  # tick 1: M01 breaks down and makes nothing
        snapshot = plant.snapshot()
        self.assertTrue(snapshot.machines[0].broken)
        self.assertEqual((plant.last_tick["breakdowns"], plant.last_tick["units_made"]), (1, 0))
        figures = plant.last_machines["M01"]
        self.assertEqual((figures["broken"], figures["broke_down"], figures["busy"]),
                         (True, True, False))  # fmt: skip
        # Its job keeps its 5 units and pauses; its expected finish counts M01 as repaired now.
        self.assertEqual((snapshot.jobs[0].state, snapshot.jobs[0].expected_finish), ("running", 2))

        plant.tick()  # tick 2: still broken, nothing made
        self.assertEqual((plant.last_tick["units_made"], plant.snapshot().jobs[0].expected_finish),
                         (0, 3))  # fmt: skip
        result = self.act(plant, "repair_machine", machine="M01")
        self.assertEqual(result.message, "M01 repaired for $100: health 100%.")
        plant.tick()  # tick 3: the last 5 units; O0-1 (due 5) ships for $300
        last = plant.last_tick
        self.assertEqual((last["units_made"], last["orders_shipped"], last["repairs"]), (5, 1, 1))
        self.assertEqual(last["cash"], 1060)  # 1000 - 100 materials - 100 repair - 4 × 10 + 300

    def test_a_late_order_pays_less_for_every_tick_late(self):
        plant = self.plant(
            [(0, "F001-001", 10, 1, 30)], adapt=lambda c: with_family(c, "F001", late_penalty=0.1)
        )
        plant.tick()
        plant.tick()  # ticks 0 and 1 pass with no job: O0-1 was due at 1
        self.queue(plant, "M01", "F001-001", 10, ["O0-1"])
        self.assertEqual(plant.snapshot().orders[0].expected_finish, 3)  # at risk: due at 1
        plant.tick()
        plant.tick()  # tick 3: O0-1 ships 2 ticks late: $300 less 2 × 10%
        last = plant.last_tick
        self.assertEqual(
            (last["revenue"], last["penalties"], last["orders_shipped_late"], last["cash"]),
            (300, 60, 1, 1100),  # 1000 - 4 × 10 running - 100 materials + 300 - 60
        )

    def test_an_order_past_due_is_cancelled_and_leaves_its_job(self):
        plant = self.plant([(0, "F001-001", 3, 1, 30), (0, "F001-001", 4, 5, 30)],
                           adapt=lambda c: with_family(c, "F001", cancel_after=2))  # fmt: skip
        self.queue(plant, "M01", "F001-001", 7, ["O0-1", "O0-2"])
        self.act(plant, "hold_job", job="J1")
        for _ in range(3):
            plant.tick()  # ticks 0 to 2: O0-1, due at 1, is 1 tick past due at most
        self.assertEqual(plant.last_tick["orders_cancelled"], 0)
        plant.tick()  # tick 3: 2 ticks past due, O0-1 is cancelled and leaves J1
        snapshot = plant.snapshot()
        self.assertEqual(plant.last_tick["orders_cancelled"], 1)
        self.assertEqual(([o.id for o in snapshot.orders], snapshot.jobs[0].orders),
                         (["O0-2"], ("O0-2",)))  # fmt: skip

        self.act(plant, "release_job", job="J1")
        plant.tick()  # tick 4: J1 starts ($70) and makes 5
        plant.tick()  # tick 5: 2 more; O0-2 ships ($120) and 3 units go to stock ($3 held)
        last = plant.last_tick
        self.assertEqual((last["revenue"], last["units_in_stock"], last["cash"]), (120, 3, 987))

    def test_a_clone_is_independent_and_writes_no_history(self):
        plant = self.plant([(0, "F001-001", 8, 3, 30)])
        self.queue(plant, "M01", "F001-001", 10, ["O0-1"])
        plant.tick()
        plant.history = history = object()  # a stand-in: the clone must not share it
        before = plant.snapshot()

        clone = plant.clone()
        self.assertEqual((clone.snapshot(), clone.history), (before, None))
        self.queue(clone, "M02", "F001-002", 5)
        self.act(clone, "repair_machine", machine="M03")
        clone.tick()
        clone.tick()
        self.assertEqual((clone.clock, clone.snapshot().orders), (3, ()))
        self.assertEqual((plant.snapshot(), plant.clock, plant.history), (before, 1, history))

    def test_check_run_stalled_reason_and_log_issue(self):
        plant = self.plant([], starting_cash=4)  # less than one unit's materials ($5 of F002)
        plant.check_run(40)  # the history ends at tick 40
        with self.assertRaisesRegex(ValueError, "ends at tick 40: run at most 40 ticks"):
            plant.check_run(41)
        self.assertEqual(
            plant.stalled_reason(),
            "nothing is in stock to sell, no job can go on, and the cash ($4) can't pay for the "
            "materials of a single unit on any machine, with the repair of a broken one",
        )
        self.assertIsNone(self.plant([]).stalled_reason())
        with self.assertLogs("digital_factory.plant.emulated", "WARNING") as logs:
            self.assertEqual(plant.log_issue("ACCESS_DENIED", "No such tool."), "LOGGED")
        self.assertIn("[ACCESS_DENIED] No such tool.", logs.output[0])

    def test_the_large_plants_rules_are_short_and_name_no_sku(self):
        text = EmulatedPlant(load(ROOT / "configs" / "large.toml"), seed=0).rules_text()
        self.assertLess(len(text), 6000)
        self.assertIsNone(re.search(r"F\d{3}-\d{3}", text))
        self.assertIn("- G5: M17, M18, M19 and M20, 20 units a tick each", text)


if __name__ == "__main__":
    unittest.main()
