"""Tests for demand sources: demand replayed from a file, and the script that writes the sample."""

import contextlib
import csv
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from digital_factory.v1.evaluation.__main__ import main as evaluation_main
from digital_factory.v1.evaluation.harness import RunSpec, run_rule
from digital_factory.v1.plant.config import DEFAULT_CONFIG_PATH, ConfigError, load
from digital_factory.v1.plant.demand import DemandError
from digital_factory.v1.plant.emulated import EmulatedPlant

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "configs" / "demand" / "sample_week.csv"
SCRIPT = ROOT / "scripts" / "make_sample_demand.py"
SYNTHETIC = '[demand]\nsource = "synthetic"\n'
CSV_DEMAND = (
    '[demand]\nsource = "csv"\npath = "demand/week.csv"\n'
    "forecast_noise = { demand = 1, price = 5.0 }\n"
)


class TestCsvDemand(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "demand").mkdir()
        shutil.copy(SAMPLE, self.dir / "demand" / "week.csv")
        self.config_path = self.write_config(CSV_DEMAND)
        with SAMPLE.open(newline="") as f:
            self.rows = {int(row["tick"]): row for row in csv.DictReader(f)}

    def write_config(self, demand_table):
        """A copy of the simple config, in the temporary folder, with this [demand] table."""
        simple = DEFAULT_CONFIG_PATH.read_text()
        self.assertEqual(simple.count(SYNTHETIC), 1)
        path = self.dir / "plant.toml"
        path.write_text(simple.replace(SYNTHETIC, demand_table))
        return path

    def plant(self):
        return EmulatedPlant(config=load(self.config_path), seed=0)

    def test_a_plant_on_the_sample_file_sells_against_exactly_the_files_demand(self):
        plant = self.plant()
        plant.inventory = 5000  # enough stock that every tick sells all it can

        for tick in range(1, 169):
            plant.tick()
            row, last = self.rows[tick], plant.last_tick
            self.assertEqual(
                (last["demand"], last["price"]), (int(row["demand"]), float(row["price"]))
            )
            self.assertEqual(last["units_sold"], int(row["demand"]))
        self.assertEqual(len(self.rows), 168)
        self.assertIn("replayed from a file that ends at tick 168", plant.rules_text())

    def test_forecasts_differ_from_the_actual_values_only_within_the_noise(self):
        plant = self.plant()
        differences = set()
        for _ in range(167):
            for tick, points in plant.forecast().items():
                point, row = points["unit"], self.rows[tick]
                demand_off = point.demand - int(row["demand"])
                price_off = point.price - float(row["price"])
                self.assertLessEqual(abs(demand_off), 1)
                self.assertLessEqual(abs(price_off), 5.0 + 1e-9)
                differences.add((demand_off, round(price_off, 2)))
            plant.tick()
        self.assertGreater(len(differences), 100)  # the noise is there
        self.assertEqual(list(plant.forecast()), [168])  # nothing past the file's end

    def test_a_run_longer_than_the_file_fails_at_start_with_a_message(self):
        message = r"A run of 169 ticks from tick 0 is longer than the demand file .*week\.csv, "
        message += r"which ends at tick 168: run at most 168 ticks\."
        runs = self.dir / "runs"

        with self.assertRaisesRegex(DemandError, message):
            run_rule(RunSpec(load(self.config_path), 0, 169), "idle", runs)
        self.assertFalse(runs.exists())  # nothing was written
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as stop:
            argv = ["run", "--config", str(self.config_path), "--who", "rules", "--ticks", "169"]
            evaluation_main(argv)
        self.assertEqual(stop.exception.code, 2)
        self.assertRegex(stderr.getvalue(), message)

    def test_a_csv_source_needs_its_file_and_its_forecast_noise(self):
        with self.assertRaisesRegex(ConfigError, r"'demand\.path' names no file"):
            load(self.write_config(CSV_DEMAND.replace("week.csv", "missing.csv")))
        with self.assertRaisesRegex(ConfigError, r"Missing key 'demand\.forecast_noise'"):
            load(self.write_config(CSV_DEMAND.replace("forecast_noise", "# forecast_noise")))


class TestSampleDemandScript(unittest.TestCase):
    def test_running_the_script_again_reproduces_the_committed_file_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "sample_week.csv"
            subprocess.run(
                [sys.executable, str(SCRIPT), str(output)], check=True, capture_output=True
            )

            self.assertEqual(output.read_bytes(), SAMPLE.read_bytes())


if __name__ == "__main__":
    unittest.main()
