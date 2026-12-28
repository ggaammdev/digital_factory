"""Tests for the write-back limits: caps on Claude's changes, from a config's [limits] table.

`configs/small_limited.toml` extends the small plant with them: at most 3 changes a tick, $500 of
repairs, and no repair_machine.
"""

import unittest
from dataclasses import replace
from pathlib import Path

from digital_factory.agent.tools import PlantTools
from digital_factory.plant.config import LimitsConfig, load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.policies.base import PlannerSettings, planner_tick
from digital_factory.policies.registry import REVIEWED_PLANNER, make_planner

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SMALL = load(CONFIGS / "small.toml")
LIMITED = load(CONFIGS / "small_limited.toml")


def planned_tools(config):
    """Tools on a new plant that the planner Claude reviews has planned tick 0 of."""
    plant, settings = EmulatedPlant(config, seed=0), PlannerSettings.default(config)
    planner_tick(plant, make_planner(REVIEWED_PLANNER, config), settings)
    return PlantTools(plant, settings)


class TestWriteBackLimits(unittest.TestCase):
    def test_only_so_many_accepted_changes_a_tick_of_any_kind(self):
        tools = planned_tools(LIMITED)
        job = tools.plant.snapshot().jobs[0].id
        refused = "Refused by the write-back limits: at most 3 changes a tick, and 3 already made"

        tools.hold_job(job)
        self.assertEqual(tools.hold_job(job), f"Job {job} is already held.")  # doesn't count
        tools.release_job(job)
        self.assertIn("set to 8 ticks", tools.set_stock_cover("F002", 8))
        before = tools.plant.snapshot()
        self.assertEqual(tools.hold_job(job), f"{refused} this tick.")
        self.assertEqual(tools.set_stock_cover("F002", 9), f"{refused} this tick.")

        self.assertEqual(tools.plant.snapshot(), before)
        self.assertEqual(tools.settings.stock_cover["F002"], 8)
        self.assertEqual(
            [a["ok"] for a in tools.turn.actions], [True, False, True, True, False, False]
        )
        tools.begin_turn()  # another turn in the same tick has no more
        self.assertIn(refused, tools.set_stock_cover("F002", 9))
        tools.plant.tick()
        self.assertIn("set to 9 ticks", tools.set_stock_cover("F002", 9))

    def test_a_kind_of_change_that_is_not_allowed_is_refused(self):
        tools = planned_tools(LIMITED)
        cash = tools.plant.snapshot().cash

        self.assertEqual(
            tools.repair_machine("M01"),
            "Refused by the write-back limits: the allowed changes are move_job, hold_job, "
            "release_job and set_stock_cover.",
        )
        self.assertEqual(tools.plant.snapshot().cash, cash)

    def test_repairs_stop_at_the_spend_limit(self):
        tools = planned_tools(replace(SMALL, limits=LimitsConfig(max_spend_per_tick=500.0)))

        self.assertIn("M01 repaired for $300", tools.repair_machine("M01"))
        self.assertEqual(
            tools.repair_machine("M02"),
            "Refused by the write-back limits: at most $500 spent on repairs a tick, and $300 "
            "already spent this tick; this would cost $300.",
        )
        self.assertIn("set to 8 ticks", tools.set_stock_cover("F002", 8))  # it costs nothing

    def test_claude_is_told_the_limits_and_the_planner_is_not_limited(self):
        rules = EmulatedPlant(LIMITED, seed=0).rules_text()

        self.assertIn("at most 3 changes, of any kind; at most $500 spent on repairs; only", rules)
        self.assertIn("(repair_machine is refused)", rules)
        self.assertNotIn("Write-back limits", EmulatedPlant(SMALL, seed=0).rules_text())
        self.assertEqual((LIMITED.name, LIMITED.families), ("small_limited", SMALL.families))
        queued = [len(planned_tools(config).plant.snapshot().jobs) for config in (SMALL, LIMITED)]
        self.assertEqual(queued[0], queued[1])
        self.assertGreater(queued[1], LIMITED.limits.max_changes_per_tick)


if __name__ == "__main__":
    unittest.main()
