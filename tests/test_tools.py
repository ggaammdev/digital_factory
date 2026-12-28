"""Tests for Claude's tools: the size of the reads on the large plant, what they say of a
hand-built state, their answers to wrong names, what the change tools do and say they did, and
the descriptions."""

import re
import unittest
from dataclasses import replace
from pathlib import Path

from digital_factory.agent.answers import LOOKUP_ROWS, RESULT_LIMIT, cut, fitted
from digital_factory.agent.tools import SHADOW_PREFIX, PlantTools, tool_descriptions
from digital_factory.evaluation.runner import run_planner
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.interface import Action, Snapshot
from digital_factory.policies.base import Plan, PlannerSettings, planner_tick
from digital_factory.policies.registry import REVIEWED_PLANNER, make_planner
from tests.test_plant import PlantTest, with_family, with_machine
from tests.test_summary import job, machine, order

ROOT = Path(__file__).resolve().parents[1]
SMALL = load(ROOT / "configs" / "small.toml")  # F001, F002 in G1 (M01, M02); F003, F004 in G2
LARGE = load(ROOT / "configs" / "large.toml")


def planned_tools(config, ticks):
    """The tools on a plant that the planner Claude reviews ran for some ticks and then planned."""
    plant, planner = EmulatedPlant(config, seed=0), make_planner(REVIEWED_PLANNER, config)
    run_planner(plant, planner, ticks)
    settings = PlannerSettings.default(config)
    plan = planner_tick(plant, planner, settings)
    tools = PlantTools(plant, settings)
    tools.begin_turn(plan)
    return tools


class HandBuilt:
    """A plant that is only a state to read, on the small plant's config."""

    config = SMALL
    applies_actions = True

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
        self.assertIn("- J3 M03 pos 0 held, F003-001 x10, for O3-1, due 9, worth $800\n", text)
        self.assertIn("costs $200 from now on. Not counted: 1 order worth $800 in held", text)
        rush = "O5-1 F003-004 x10 $800, due 8, finish 6, J4 M04 pos 0, rush, new"
        self.assertIn(f"Other rush orders: 1\n- {rush}\n", text)
        # F002-001 takes 0.8 of its family's orders, 8 units a tick: its cover is 48 units, its
        # 20 units last to tick 7, and J5 finishes in tick 9: 16 units lost, at $115.84 less $68.42.
        self.assertIn("- F002 (G1): 1 SKU short, 0 with no stock, loses about $759", text)
        self.assertIn("M03 0 (80%), M04 2 (80% BROKEN)", text)
        self.assertIn("Queued 1 job for 1 order (10 units). New jobs by group: G2 1.", text)

    def test_a_held_job_for_stock_loses_by_the_tick_and_comes_after_held_orders(self):
        tools = hand_built()
        jobs = [
            replace(job, state="held", expected_finish=None) if job.id == "J5" else job
            for job in tools.plant.state.jobs
        ]
        tools.plant.state = replace(tools.plant.state, jobs=tuple(jobs))

        text = tools.get_overview()

        short = "1 SKU short, 0 with no stock; its job is held, which loses about $379 a tick once"
        self.assertIn(f"- F002 (G1): {short} out of stock; worst J5 M01", text)
        self.assertLess(text.index("- J3 M03 pos 0 held"), text.index("- J5 M01 pos 0 held"))

    def test_find_orders_filters_and_answers_wrong_names_in_words(self):
        tools = hand_built()

        self.assertIn("\n- O2-1 ", tools.find_orders(status="at risk", machine="M02"))
        self.assertEqual(tools.find_orders(status="held", family=" f003").count("\n- "), 1)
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

    def test_a_stock_familys_cover_says_what_it_stocks_and_loses_and_how_long_a_job_lasts(self):
        tools = hand_built()
        text = tools.get_family("F002")

        self.assertIn("Cover: 6 ticks", text)
        self.assertIn("At this cover it stocks 5 of the 5 SKUs", text)
        # 10 units a tick: 8 of F002-001, and half a unit of each of the 4 others, with no job.
        self.assertIn("at least 10 units of a SKU, which at the expected demand last about", text)
        self.assertIn("about 1.2 ticks for a best seller and 20 ticks for another SKU.", text)
        self.assertIn("5 SKUs short, 4 with no stock, 4 with no job until the next plan.", text)
        lost = "Those it doesn't stock are expected to be ordered 10 units a tick in all: sales"
        self.assertIn(lost, tools.set_stock_cover("F002", 0))
        self.assertIn("J5 M01 pos 0, F002-001 x10, for stock (20 left, lasts to 7)", text)


class TestJobChanges(PlantTest):
    def tools(self):
        """Tools on a tiny plant with two orders of 10 units at $30, due at tick 1, that lose 10%
        a tick late. M01 makes 5 units a tick, J1 and then J2: they finish in ticks 1 and 3."""
        plant = self.plant(
            [(0, "F001-001", 10, 1, 30), (0, "F001-002", 10, 1, 30)],
            adapt=lambda config: with_family(config, "F001", late_penalty=0.1),
        )
        self.queue(plant, "M01", "F001-001", 10, ["O0-1"])
        self.queue(plant, "M01", "F001-002", 10, ["O0-2"])
        return PlantTools(plant, PlannerSettings.default(plant.config))

    def test_a_moved_job_and_what_the_move_changes(self):
        tools = self.tools()

        answer = tools.move_job("J2", "M02", 0)

        self.assertEqual(
            answer,
            "Job J2 moved to M02 at position 0.\n"
            "J2 M02 pos 0, F001-002 x10, for O0-2, due 1, finish 1. "
            "Before: M01 pos 1, finish 3, loses $60.\n"
            "It adds no changeover.\n"
            "Lateness costs $0 from now on, $60 less than before (O0-2 $60 less).",
        )
        self.assertEqual([m.queue for m in tools.plant.snapshot().machines], [("J1",), ("J2",), ()])
        self.assertEqual(
            tools.turn.actions,
            [
                {
                    "kind": "move_job",
                    "args": {"job": "J2", "machine": "M02", "position": 0},
                    "ok": True,
                    "message": "Job J2 moved to M02 at position 0.",
                    "applied": True,
                }
            ],
        )
        refused = tools.move_job("j2 ", "m03", 0)
        self.assertIn("M03 is in group G2", refused)
        self.assertEqual([a["applied"] for a in tools.turn.actions], [True, False])
        self.assertEqual(
            tools.turn.actions[1]["args"], {"job": "J2", "machine": "M03", "position": 0}
        )

    def test_a_change_says_the_changeovers_it_adds_or_saves(self):
        def two_families(config):
            other = replace(config.families[0], name="F003")
            config = replace(config, families=(*config.families, other))
            return with_machine(config, "M01", changeover_ticks=1)

        plant = self.plant([], adapt=two_families)
        for sku in ("F001-001", "F003-001", "F001-002"):
            self.queue(plant, "M01", sku, 5)
        tools = PlantTools(plant, PlannerSettings.default(plant.config))

        held = tools.hold_job("J2")
        released = tools.release_job("J2")
        moved = tools.move_job("J2", "M01", 2)  # after both jobs of F001

        self.assertIn("\nWhile held it saves 2 changeovers, 10 units of output.\n", held)
        self.assertIn("\nIt adds 2 changeovers, 10 units of output.\n", released)
        self.assertIn("\nIt saves 1 changeover, 5 units of output.\n", moved)

    def test_holding_a_job_for_stock_says_what_running_out_costs(self):
        # 2 units a tick over the forecast's 3 ticks, sold at $10 with $5 of materials.
        plant = self.plant([(1, "F002-001", 6, 0, 10)])
        self.queue(plant, "M03", "F002-001", 10)
        tools = PlantTools(plant, PlannerSettings.default(plant.config))

        answer = tools.hold_job("J1")

        lost = "None is left: each tick without stock loses about $10 of sales, less materials."
        self.assertIn(f"queues that much less of F002-001. {lost}\n", answer)

    def test_a_held_job_doesnt_look_like_a_gain_and_a_release_puts_it_back(self):
        tools = self.tools()

        held = tools.hold_job("J1")

        self.assertIn("J1 M01 pos 0 held, F001-001 x10, for O0-1, due 1. Before: M01 pos 0", held)
        self.assertIn("its order, worth $300, can't ship; it is cancelled if still open at", held)
        # J2 now finishes in time; what holding J1 costs is not counted as saved.
        self.assertIn("The other jobs: lateness costs $0 from now on, $60 less than before", held)
        self.assertEqual(tools.plant.snapshot().jobs[0].state, "held")

        released = tools.release_job("J1")

        self.assertIn("lateness costs $60 from now on, $60 more than before (O0-2 $60", released)
        self.assertEqual(tools.plant.snapshot().jobs[0].state, "queued")


class TestOtherChanges(unittest.TestCase):
    def test_a_stock_cover_is_changed_and_used_by_the_next_plan(self):
        tools = planned_tools(SMALL, 8)
        planner = make_planner(REVIEWED_PLANNER, SMALL)
        snapshot, forecast = tools.plant.snapshot(), tools.plant.forecast()
        self.assertEqual(planner.plan(snapshot, forecast, tools.settings, SMALL).actions, ())

        answer = tools.set_stock_cover("F002", 40)

        self.assertIn("Stock cover of F002 set to 40 ticks; it was 6.\n", answer)
        self.assertEqual(tools.settings, PlannerSettings({"F002": 40, "F004": 6}))
        plan = planner_tick(tools.plant, planner, tools.settings)
        self.assertEqual({a.args["sku"][:4] for a in plan.actions}, {"F002"})
        units = sum(a.args["qty"] for a in plan.actions)
        self.assertIn(f"about {len(plan.actions)} jobs for F002: {units} units, ", answer)
        self.assertIn("in ticks, still in force: F002 40 (own 6).\n", tools.get_overview())

        self.assertIn("from 0 to 48, not 49", tools.set_stock_cover("F002", 49))
        self.assertIn("F001 is made to order", tools.set_stock_cover("F001", 5))
        self.assertIn("is 40 ticks already", tools.set_stock_cover("F002", 40))
        self.assertEqual([a["ok"] for a in tools.turn.actions], [True, False, False, False])
        self.assertEqual(tools.turn.actions[0]["args"], {"family": "F002", "ticks": 40})

    def test_a_plant_that_applies_nothing_gets_its_own_cover_back_the_next_turn(self):
        class Shadow(EmulatedPlant):
            applies_actions = False

        settings = PlannerSettings.default(SMALL)
        tools = PlantTools(Shadow(SMALL, seed=0), settings)

        self.assertTrue(tools.set_stock_cover("F002", 9).startswith(SHADOW_PREFIX))

        self.assertEqual(tools.settings.stock_cover["F002"], 9)
        self.assertEqual([(a["ok"], a["applied"]) for a in tools.turn.actions], [(True, False)])
        tools.begin_turn()
        self.assertEqual((tools.settings, tools.turn.actions), (settings, []))

    def test_a_repair_says_how_the_machine_was_and_an_issue_is_no_change(self):
        tools = planned_tools(SMALL, 8)
        cash = tools.plant.snapshot().cash

        answer = tools.repair_machine("M01")

        self.assertIn("M01 repaired for $300: health 100%.\nIt was working, at health ", answer)
        self.assertIn(f"Cash left: ${round(cash - 300)}.", answer)
        with self.assertLogs("digital_factory.plant.emulated", "WARNING"):
            self.assertEqual(tools.log_issue("NOT_POSSIBLE", "Cancel an order."), "LOGGED")
        self.assertEqual([a["kind"] for a in tools.turn.actions], ["repair_machine"])


class TestDescriptions(unittest.TestCase):
    def test_they_are_as_long_for_the_large_plant_and_name_no_family(self):
        small, large = tool_descriptions(SMALL), tool_descriptions(LARGE)

        self.assertEqual(list(small), list(hand_built().functions()))
        lengths = [sum(map(len, texts.values())) for texts in (small, large)]
        self.assertLess(max(lengths) / min(lengths), 1.1)
        self.assertIsNone(re.search(r"F\d{3}", "".join(large.values())))


if __name__ == "__main__":
    unittest.main()
