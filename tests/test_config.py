"""Tests for the plant config and its generator: the committed plants, their helpers and errors."""

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

from digital_factory.plant.config import ConfigError, load
from digital_factory.plant.generate import Shape, generate

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
# The settings the committed configs were written with.
SHAPES = {
    "small": Shape("small", skus=20, families=4, stock_families=2, groups=2, machines=4,
                   orders_per_tick=3, load=0.95),
    "large": Shape("large", skus=5000, families=100, stock_families=30, groups=5, machines=20,
                   orders_per_tick=20, load=0.9, running_cost_share=0.15),
}  # fmt: skip
SMALL = (CONFIGS / "small.toml").read_text()


class TestCommittedPlants(unittest.TestCase):
    def test_the_large_plant_has_its_shape_and_loads_in_under_a_second(self):
        start = time.perf_counter()
        config = load(CONFIGS / "large.toml")
        seconds = time.perf_counter() - start

        self.assertLess(seconds, 1.0)
        self.assertEqual(config.sku_count, 5000)
        self.assertEqual(len(config.families), 100)
        self.assertEqual(sum(family.kind == "stock" for family in config.families), 30)
        self.assertEqual((len(config.groups), len(config.machines)), (5, 20))
        self.assertEqual(len(load(CONFIGS / "small.toml").families), 4)

    def test_the_helpers_find_a_skus_family_share_and_machines(self):
        config = load(CONFIGS / "large.toml")

        self.assertEqual(config.family_of("F037-012"), config.family("F037"))
        self.assertEqual(config.skus("F001")[:2], ("F001-001", "F001-002"))
        self.assertAlmostEqual(sum(config.sku_share(sku) for sku in config.skus("F005")), 1.0)
        top = config.family("F005").top_skus
        self.assertAlmostEqual(config.sku_share("F005-001") * top, 0.8)
        self.assertEqual([m.group for m in config.machines_of("G2")], ["G2"] * 4)
        for name in ("F001-000", "F001-051", "F001-1", "F101-001", "F001"):
            self.assertFalse(config.has_sku(name), name)
        with self.assertRaisesRegex(KeyError, "F001-051"):
            config.family_of("F001-051")

    def test_the_generator_gives_the_committed_bytes_and_rates_at_the_load(self):
        for name, shape in SHAPES.items():
            self.assertEqual(generate(shape), (CONFIGS / f"{name}.toml").read_text(), name)
        config = load(CONFIGS / "small.toml")
        for group in config.groups:
            families = [f for f in config.families if f.group == group.name]
            work = sum(f.orders_per_tick * sum(f.qty) / 2 for f in families)
            capacity = sum(m.rate for m in config.machines_of(group.name))
            self.assertLessEqual(work / capacity, 0.95)
            self.assertGreater(work / capacity, 0.7)

    def test_the_plant_with_no_stock_kept_differs_from_the_large_one_in_nothing_else(self):
        large, no_stock = load(CONFIGS / "large.toml"), load(CONFIGS / "large_no_stock.toml")
        stock = [family for family in no_stock.families if family.kind == "stock"]

        self.assertEqual([family.stock_cover for family in stock], [0] * 30)
        families = tuple(
            replace(family, stock_cover=0) if family.kind == "stock" else family
            for family in large.families
        )
        self.assertEqual(no_stock, replace(large, name="large_no_stock", families=families))


class TestConfigErrors(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / "small.toml").write_text(SMALL)

    def small_with(self, old, new):
        """A temporary copy of the small config with the first `old` replaced by `new`."""
        self.assertIn(old, SMALL)
        path = self.folder / "plant.toml"
        path.write_text(SMALL.replace(old, new, 1))
        return path

    def test_a_bad_value_fails_with_an_error_naming_its_key(self):
        cases = {
            ("rate = 12", "rate = 12\nrat = 12"): r"Unknown key 'machines\[0\]\.rat'",
            ("qty = [5, 40]", "qty = [40, 5]"): r"'families\[0\]\.qty' starts above where it ends",
            ("skus = 5", "skus = 0"): r"'families\[0\]\.skus' must be more than zero",
            ("stock_cover = 6", "stock_cover = 6\ndue_in = [1, 2]"): r"'families\[1\]\.due_in' is",
            ("cancel_after = 12", "cancel_after = 12\nstock_cover = 6"): r"'families\[0\]\.stock_c",
            ('group = "G1"', 'group = "G9"'): r"'machines\[0\]\.group' names an unknown group",
        }
        for (old, new), message in cases.items():
            with self.assertRaisesRegex(ConfigError, message):
                load(self.small_with(old, new))

    def test_a_family_whose_group_has_no_machine_fails(self):
        no_g2 = SMALL.replace('group = "G2"\nrate', 'group = "G1"\nrate')
        path = self.folder / "plant.toml"
        path.write_text(no_g2)

        with self.assertRaisesRegex(ConfigError, r"'families\[2\]\.group' .* has no machine"):
            load(path)

    def test_extends_replaces_the_keys_it_sets_and_limits_name_claudes_changes(self):
        path = self.folder / "limited.toml"
        path.write_text(
            'extends = "small.toml"\nname = "small_limited"\n[limits]\n'
            'max_changes_per_tick = 3\nallowed_actions = ["move_job", "set_stock_cover"]\n'
        )
        config = load(path)

        self.assertEqual((config.name, config.limits.max_changes_per_tick), ("small_limited", 3))
        self.assertEqual(len(config.families), 4)
        path.write_text(path.read_text().replace('"move_job"', '"queue_job"'))
        with self.assertRaisesRegex(ConfigError, r"'limits\.allowed_actions' .* 'queue_job'"):
            load(path)


if __name__ == "__main__":
    unittest.main()
