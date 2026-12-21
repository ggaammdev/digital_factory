"""Tests for plant configs: a TOML file defines the plant, and Claude is told its rules."""

import tempfile
import unittest
from pathlib import Path

from digital_factory.v1.agent.control import load_system_instruction
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.plant.config import DEFAULT_CONFIG_PATH, ConfigError, load
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.plant.interface import Action

SIMPLE = DEFAULT_CONFIG_PATH.read_text()


class TestPlantConfig(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "plant.toml"

    def simple_with(self, old, new):
        """A temporary copy of the simple config with `old` replaced by `new`."""
        self.assertEqual(SIMPLE.count(old), 1)
        self.path.write_text(SIMPLE.replace(old, new))
        return self.path

    def test_a_changed_number_reaches_the_plant_the_rules_text_and_the_tools(self):
        plant = EmulatedPlant(config=load(self.simple_with("unit_cost = 50.0", "unit_cost = 70.0")))

        result = plant.apply(Action("start_job", {"order_id": "J1", "qty": 4}))

        self.assertEqual(result.message, "Job J1 started. Cost: $280. Est. Duration: 5 ticks.")
        self.assertEqual(plant.snapshot().cash, 5000 - 4 * 70)
        instruction = load_system_instruction(plant)
        self.assertIn("Starting a job costs $70 per unit in materials", instruction)
        self.assertIn("Materials cost $70 per unit", PlantTools(plant).descriptions["start_job"])

    def test_an_unknown_key_fails_with_an_error_naming_it(self):
        path = self.simple_with("capacity = 30", "capacity = 30\ncapcity = 12")

        with self.assertRaisesRegex(ConfigError, r"Unknown key 'machines\[0\]\.capcity'"):
            load(path)

    def test_a_missing_key_or_a_number_that_is_not_positive_fails_naming_the_key(self):
        with self.assertRaisesRegex(ConfigError, r"Missing key 'products\[0\]\.demand\.phase'"):
            load(self.simple_with("phase = 0\n", ""))
        with self.assertRaisesRegex(ConfigError, r"'machines\[0\]\.capacity' must be more than"):
            load(self.simple_with("capacity = 30", "capacity = 0"))

    def test_a_product_no_machine_makes_fails_naming_it(self):
        product = SIMPLE[SIMPLE.index("[[products]]") : SIMPLE.index("[[machines]]")]
        spare = product.replace('name = "unit"', 'name = "spare"')

        with self.assertRaisesRegex(ConfigError, r"No machine makes the product 'spare'"):
            load(self.simple_with("[[machines]]", spare + "[[machines]]"))


if __name__ == "__main__":
    unittest.main()
