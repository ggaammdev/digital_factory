"""Tests for write-back limits: caps on the agent's actions, from a config's [limits] table.

`configs/limited.toml` extends the complex plant with them: at most 8 units
started and $1000 spent per tick, and only start_job and repair_machine.
"""

import tempfile
import unittest
from pathlib import Path

from digital_factory.v1.agent.tools import REFUSED_BY_LIMITS, PlantTools
from digital_factory.v1.plant.config import DEFAULT_CONFIG_PATH, ConfigError, load
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.policies.base import rule_tick
from digital_factory.v1.policies.rules import POLICIES

CONFIGS = DEFAULT_CONFIG_PATH.parent
LIMITED = load(CONFIGS / "limited.toml")
COMPLEX = load(CONFIGS / "complex.toml")


class TestWriteBackLimits(unittest.TestCase):
    def setUp(self):
        self.plant = EmulatedPlant(LIMITED, seed=0)
        self.tools = PlantTools(self.plant)

    def test_a_start_over_the_unit_limit_is_refused_and_one_under_it_works(self):
        before = self.plant.snapshot()

        message = self.tools.start_job("J1", 9, product="A", machine="M2")

        self.assertEqual(
            message,
            "Refused by the write-back limits: at most 8 units started per tick, "
            "and 0 already started this tick.",
        )
        self.assertEqual(self.plant.snapshot(), before)
        self.assertEqual(self.tools.turn.actions[-1]["ok"], False)
        self.assertIn("Job J2 started", self.tools.start_job("J2", 5, product="A", machine="M2"))
        # The 5 units count against the tick's 8, until the clock moves.
        self.assertIn(REFUSED_BY_LIMITS, self.tools.start_job("J3", 4, product="B", machine="M3"))
        self.plant.tick()
        self.assertIn("Job J4 started", self.tools.start_job("J4", 8, product="B", machine="M3"))
        # 8 B cost $960, so a $250 repair would pass the $1000 a tick.
        self.assertIn("at most $1000 spent per tick", self.tools.repair_machine("M1"))

    def test_an_action_kind_that_is_not_allowed_is_refused(self):
        self.tools.start_job("J1", 2, product="A", machine="M2")
        before = self.plant.snapshot()

        messages = {self.tools.cancel_job("J1"), self.tools.change_shift()}

        allowed = f"{REFUSED_BY_LIMITS}the allowed actions are start_job and repair_machine."
        self.assertEqual(messages, {allowed})
        self.assertEqual(self.plant.snapshot(), before)

    def test_claude_is_told_the_limits_and_the_rules_are_not_limited(self):
        complex_plant = EmulatedPlant(COMPLEX, seed=0)

        self.assertIn("at most 8 units started", self.plant.rules_text())
        self.assertNotIn("Write-back limits", complex_plant.rules_text())
        self.assertEqual(self.tools.descriptions, PlantTools(complex_plant).descriptions)
        rule_tick(self.plant, POLICIES["max_production"])
        self.assertGreater(sum(m.in_production for m in self.plant.snapshot().machines), 8)


class TestExtends(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / "parent.toml").write_text(DEFAULT_CONFIG_PATH.read_text())

    def config(self, name, text):
        path = self.folder / name
        path.write_text(text)
        return path

    def test_a_config_takes_the_keys_of_the_one_it_extends_and_replaces_its_own(self):
        child = self.config(
            "child.toml",
            'extends = "parent.toml"\nname = "child"\nstarting_cash = 7000.0\n'
            '[limits]\nallowed_actions = ["start_job"]\n',
        )

        config = load(child)

        parent = load(self.folder / "parent.toml")
        self.assertEqual((config.name, config.starting_cash), ("child", 7000.0))
        self.assertEqual((config.products, config.machines), (parent.products, parent.machines))
        self.assertEqual(config.limits.allowed_actions, ("start_job",))
        self.assertEqual(LIMITED.machines, COMPLEX.machines)
        grandchild = self.config("grandchild.toml", 'extends = "child.toml"\nname = "g"\n')
        with self.assertRaisesRegex(ConfigError, r"'extends' = 'child.toml': .*one level"):
            load(grandchild)

    def test_an_unknown_action_in_the_limits_fails_naming_the_key(self):
        path = self.config(
            "bad.toml", 'extends = "parent.toml"\n[limits]\nallowed_actions = ["fly"]\n'
        )

        with self.assertRaisesRegex(ConfigError, r"'limits\.allowed_actions' names an unknown"):
            load(path)


if __name__ == "__main__":
    unittest.main()
