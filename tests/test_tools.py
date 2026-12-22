"""Tests for the tools Claude reads the plant with: their size on the large plant, what they say
of a hand-built state, their answers to wrong names, and their descriptions."""

import re
import unittest
from dataclasses import replace
from pathlib import Path

from digital_factory.agent.tools import (
    LOOKUP_ROWS,
    RESULT_LIMIT,
    PlantTools,
    cut,
    fitted,
    tool_descriptions,
)
from digital_factory.evaluation.runner import run_planner
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.interface import Action, Snapshot
from digital_factory.policies.base import Plan, PlannerSettings, planner_tick
from digital_factory.policies.planners import DEFAULT_PLANNER, PLANNERS
from tests.test_summary import job, machine, order

ROOT = Path(__file__).resolve().parents[1]
SMALL = load(ROOT / "configs" / "small.toml")  # F001, F002 in G1 (M01, M02); F003, F004 in G2
LARGE = load(ROOT / "configs" / "large.toml")


def planned_tools(config, ticks):
    """The tools on a plant that the default planner ran for some ticks and then planned."""
    plant, planner = EmulatedPlant(config, seed=0), PLANNERS[DEFAULT_PLANNER]
    run_planner(plant, planner, ticks)
    settings = PlannerSettings.default(config)
    plan = planner_tick(plant, planner, settings)
    tools = PlantTools(plant, settings)
    tools.begin_turn(plan)
    return tools


class HandBuilt:
    """A plant that is only a state to read, on the small plant's config."""

    config = SMALL

    def __init__(self, state, forecast):
        self.state, self.expected = state, forecast

    def snapshot(self):
        return self.state

    def forecast(self):
        return self.expected


def hand_built():
    """Tools on a state at tick 5: a late order, one at risk, a rush order and one in a held job,
    M04 broken with a job queued, and F002-001 short of stock. Orders are 10 units at $80."""
    state = Snapshot(
        tick=5,
        cash=1234.5,
        stock={"F002-001": 20},
        orders=(
            order("O1-1", "F001-001", due_at=4, job="J1", finish=8),
            order("O2-1", "F001-002", due_at=6, job="J2", finish=8),
            order("O3-1", "F003-001", due_at=9, job="J3"),
            order("O5-1", "F003-004", due_at=8, job="J4", finish=6, rush=True),
        ),
        jobs=(
            replace(job("J1", "M01", "F001-001", "running", 8), orders=("O1-1",), due_at=4),
            job("J5", "M01", "F002-001", "queued", 9),
            replace(job("J2", "M02", "F001-002", "running", 8), orders=("O2-1",), due_at=6),
            replace(job("J3", "M03", "F003-001", "held", None), orders=("O3-1",), due_at=9),
            replace(job("J4", "M04", "F003-004", "queued", 6), orders=("O5-1",), due_at=8),
        ),
        machines=(
            machine("M01", "G1"),
            machine("M02", "G1"),
            machine("M03", "G2"),
            machine("M04", "G2", broken=True),
        ),
        last_tick={},
    )
    tools = PlantTools(HandBuilt(state, {6: {"F002": 10.0}}), PlannerSettings({"F002": 6}))
    queued = {"machine": "M04", "sku": "F003-004", "qty": 10, "orders": ["O5-1"]}
    tools.begin_turn(Plan((Action("queue_job", queued),), "Queued 1 job for 1 order (10 units)."))
    return tools


class TestSize(unittest.TestCase):
    def test_every_answer_on_the_large_plant_after_20_ticks_is_under_6000_characters(self):
        tools = planned_tools(LARGE, 20)
        state = tools.plant.snapshot()
        busiest = max({j.family for j in state.jobs}, key=[j.family for j in state.jobs].count)

        overview, found = tools.get_overview(), tools.find_orders()
        answers = [overview, found, tools.get_family(busiest)]
        answers += [tools.get_machine(m.name) for m in state.machines]

        self.assertLess(max(map(len, answers)), RESULT_LIMIT)
        self.assertEqual(RESULT_LIMIT, 6_000)
        self.assertEqual(found.count("\n- O"), LOOKUP_ROWS)
        self.assertIn(f"and {len(state.orders) - LOOKUP_ROWS} more: add a filter", found)
        self.assertEqual(tools.turn.reads[:3], ["get_overview", "find_orders", "get_family"])
        self.assertEqual(tools.turn.state["totals"]["open_orders"], len(state.orders))

    def test_an_answer_over_the_limit_gets_shorter_lists_and_says_what_it_leaves_out(self):
        rows = ["x" * 500] * 40
        text = fitted(lambda most: "\n".join(cut(rows, most, "add a filter.")), LOOKUP_ROWS)
        self.assertLess(len(text), RESULT_LIMIT)
        self.assertTrue(text.endswith("- ... and 30 more: add a filter."))

        endless = fitted(lambda most: "first line\n" + "x" * 7_000, LOOKUP_ROWS)
        self.assertLess(len(endless), RESULT_LIMIT)
        self.assertIn("(Cut here: the whole answer has 7011 characters.", endless)


class TestAnswers(unittest.TestCase):
    def test_the_overview_of_a_hand_built_state_lists_what_needs_attention(self):
        text = hand_built().get_overview()

        # O1-1 is 1 tick late now and 4 when it finishes: 3 more ticks at 5% of $800.
        # O2-1 will be 2 ticks late: 10%.
        late = "O1-1 F001-001 x10 $800, due 4, finish 8, loses $120, J1 M01 running"
        self.assertIn(f"Late orders: 1\n- {late}\n", text)
        self.assertIn("Orders at risk: 1\n- O2-1 F001-002 x10 $800, due 6, finish 8", text)
        self.assertIn("Broken machines with queued work: 1\n- M04 (G2): 1 job for 1 order", text)
        self.assertIn("- J3 M03 pos 0 held, F003-001 x10, for O3-1, due 9\n", text)
        rush = "O5-1 F003-004 x10 $800, due 8, finish 6, J4 M04 pos 0, rush, new"
        self.assertIn(f"Other rush orders: 1\n- {rush}\n", text)
        # F002-001 takes 0.8 of its family's orders, 8 units a tick: its cover is 48 units, its
        # 20 units last to tick 7, and J5 finishes in tick 9: 16 units lost at $115.84.
        self.assertIn("- F002 (G1): 1 SKU short, 0 with no stock, loses about $1853", text)
        self.assertIn("M03 0 (80%), M04 2 (80% BROKEN)", text)
        self.assertIn("Queued 1 job for 1 order (10 units). New jobs by group: G2 1.", text)

    def test_find_orders_filters_and_answers_wrong_names_in_words(self):
        tools = hand_built()

        self.assertIn("\n- O2-1 ", tools.find_orders(status="at risk", machine="M02"))
        self.assertEqual(tools.find_orders(status="held", family="F003").count("\n- "), 1)
        self.assertIn("F002 is made to stock", tools.find_orders(sku="F002-001"))
        self.assertIn("use open, late, at_risk, rush, held", tools.find_orders(status="overdue"))
        self.assertIn("F001-001 to F001-005", tools.find_orders(sku="F001-009"))
        self.assertIn("The machines are M01, M02, M03 and M04", tools.get_machine("M9"))
        self.assertIn("F001 to F004", tools.get_family("bolts"))

    def test_a_machines_queue_shows_the_positions_that_move_job_uses_and_the_changeovers(self):
        tools = planned_tools(SMALL, 14)
        machine = max(tools.plant.snapshot().machines, key=lambda m: len(m.queue))
        last = machine.queue[-1]

        moved = tools.plant.apply(
            Action("move_job", {"job": last, "machine": machine.name, "position": 1})
        )

        self.assertTrue(moved.ok)
        text = tools.get_machine(machine.name)
        self.assertIn(f"\n- pos 1: {last}, ", text)
        self.assertIn("\n- running: ", text)
        self.assertIn(", changeover\n", text)

    def test_a_stock_familys_cover_says_how_many_skus_it_stocks(self):
        text = hand_built().get_family("F002")

        self.assertIn("Cover: 6 ticks", text)
        self.assertIn("At this cover it stocks 5 of the 5 SKUs", text)
        self.assertIn("J5 M01 pos 0, F002-001 x10, for stock (20 left, lasts to 7)", text)


class TestDescriptions(unittest.TestCase):
    def test_they_are_as_long_for_the_large_plant_and_name_no_family(self):
        small, large = tool_descriptions(SMALL), tool_descriptions(LARGE)

        self.assertEqual(list(small), list(hand_built().functions()))
        lengths = [sum(map(len, texts.values())) for texts in (small, large)]
        self.assertLess(max(lengths) / min(lengths), 1.1)
        self.assertIsNone(re.search(r"F\d{3}", "".join(large.values())))


if __name__ == "__main__":
    unittest.main()
