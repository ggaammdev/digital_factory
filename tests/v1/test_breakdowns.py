"""Tests for random breakdowns, on the two-machine config with breakdowns on M1."""

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from digital_factory.v1.agent.control import FactoryAgent, load_system_instruction
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.evaluation.metrics import compute
from digital_factory.v1.plant.config import ConfigError, load
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.history import History
from digital_factory.v1.plant.interface import Action
from digital_factory.v1.policies.rules import POLICIES
from tests.v1.test_agent import ScriptedChatModel
from tests.v1.test_machines import TWO_MACHINES

NO_BREAKDOWNS = "breakdown = { below_health = 0, max_probability = 0.0 }"
# M1 breaks down below 60 health, with a chance of up to 50% a tick; M2 never does.
WITH_BREAKDOWNS = TWO_MACHINES.replace(
    NO_BREAKDOWNS, "breakdown = { below_health = 60, max_probability = 0.5 }", 1
)


def write_config(folder, text=WITH_BREAKDOWNS):
    path = Path(folder) / "breaks.toml"
    path.write_text(text)
    return path


def m1(plant):
    return next(view for view in plant.snapshot().machines if view.name == "M1")


def run_until_m1_breaks(plant, ticks=200):
    """Keep a one-unit job of A running on M1 and tick until M1 breaks down; return the tick."""
    for _ in range(ticks):
        if not plant.active_jobs:
            job = {"order_id": f"J{plant.factory_clock}", "qty": 1, "product": "A", "machine": "M1"}
            assert plant.apply(Action("start_job", job)).ok
        plant.forecast()  # asking for a forecast draws nothing the breakdowns depend on
        plant.tick()
        if plant.broken["M1"]:
            return plant.factory_clock
    raise AssertionError(f"M1 didn't break down in {ticks} ticks")


class TestBreakdowns(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.db = os.path.join(tmp.name, "plant.db")
        self.config = load(write_config(tmp.name))
        self.plant = EmulatedPlant(self.config, seed=0, history=History(self.db))

    def test_a_machine_below_the_threshold_breaks_its_jobs_pause_and_resume_after_a_repair(self):
        self.plant.health["M1"] = 30.0  # a 25% chance a tick, rising as the jobs wear it

        broke_at = run_until_m1_breaks(self.plant)

        # The same seed breaks it at the same tick.
        again = EmulatedPlant(self.config, seed=0)
        again.health["M1"] = 30.0
        self.assertEqual(run_until_m1_breaks(again), broke_at)
        self.assertTrue(m1(self.plant).broken)
        self.assertIn("broken down (its jobs are paused", self.plant.status_text())
        (job,) = self.plant.snapshot().jobs
        refused = self.plant.apply(
            Action("start_job", {"order_id": "X", "qty": 1, "product": "A", "machine": "M1"})
        )
        self.assertEqual(
            refused.message,
            "Machine M1 has broken down: its jobs are paused. Repair it to start a job.",
        )
        for _ in range(3):
            self.plant.tick()
        self.assertEqual(self.plant.snapshot().jobs, (job,))  # paused: no tick taken off

        repaired = self.plant.apply(Action("repair_machine", {"machine": "M1"}))

        self.assertTrue(repaired.ok)
        self.assertFalse(m1(self.plant).broken)
        self.assertEqual(self.plant.health["M1"], 100.0)  # above the threshold: no more breaks
        for _ in range(job.ticks_left):  # the job resumes and finishes on time
            self.assertEqual([j.id for j in self.plant.snapshot().jobs], [job.id])
            self.plant.tick()
        self.assertEqual(self.plant.snapshot().jobs, ())
        with closing(sqlite3.connect(self.db)) as conn:
            broken_ticks = [
                tick
                for (tick,) in conn.execute(
                    "SELECT tick FROM machine_history WHERE machine = 'M1' AND broken = 1"
                )
            ]
        self.assertEqual(broken_ticks, [broke_at, broke_at + 1, broke_at + 2, broke_at + 3])
        downtime = compute(self.db).machines
        self.assertEqual((downtime["M1"].downtime_ticks, downtime["M2"].downtime_ticks), (4, 0))

    def test_a_machine_above_the_threshold_never_breaks(self):
        self.plant.health["M1"] = 60.0  # at the threshold, not below it
        self.plant.health["M2"] = 0.0  # M2's config has no breakdowns

        for _ in range(300):
            self.plant.tick()

        self.assertEqual(self.plant.broken, {"M1": False, "M2": False})

    def test_the_rules_repair_a_broken_machine_and_the_autopilot_waits_for_its_repair(self):
        self.plant.apply(
            Action("start_job", {"order_id": "J1", "qty": 10, "product": "A", "machine": "M1"})
        )
        self.plant.broken["M1"] = True  # broken down and full

        for name in ("max_production", "match_forecast"):
            decision = POLICIES[name].decide(
                self.plant.snapshot(), self.plant.forecast(), self.config
            )
            repairs = [a for a in decision.actions if a.kind == "repair_machine"]
            self.assertEqual(repairs, [Action("repair_machine", {"machine": "M1"})], name)

        agent = FactoryAgent(PlantTools(self.plant), "", llm=ScriptedChatModel(replies=[]))
        self.plant.cash_balance = 200.0  # pays for M1's repair ($150): its job can still finish
        self.assertIsNone(agent.autopilot_stop_reason([]))
        self.plant.cash_balance = 5.0  # no repair, and no materials for anything else
        self.assertEqual(
            agent.autopilot_stop_reason([]),
            "the machines are broken down or there isn't enough cash for their materials",
        )

    def test_claude_is_told_of_breakdowns_and_a_chance_over_1_is_refused(self):
        tools = PlantTools(self.plant)
        rules = load_system_instruction(self.plant)

        self.assertIn("M1 below 60 health, up to 50%. M2 never breaks down.", rules)
        self.assertIn("ends a breakdown", tools.descriptions["repair_machine"])
        simple = EmulatedPlant(seed=0)
        self.assertNotIn("break", simple.rules_text() + str(PlantTools(simple).descriptions))

        too_likely = WITH_BREAKDOWNS.replace("max_probability = 0.5", "max_probability = 1.5")
        with self.assertRaises(ConfigError) as raised:
            load(write_config(self.dir, too_likely))
        self.assertIn(
            "'machines[0].breakdown.max_probability' must be at most 1", str(raised.exception)
        )


if __name__ == "__main__":
    unittest.main()
