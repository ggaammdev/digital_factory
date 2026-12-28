"""Tests for the evaluation report, on a small synthetic runs folder: nothing here reads the real
runs or calls Claude."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from digital_factory.evaluation.__main__ import main
from digital_factory.evaluation.report import (
    CHANGE_WORDS,
    PLANNER_WORDS,
    NoRuns,
    write_report,
)
from digital_factory.plant.config import CHANGE_KINDS
from digital_factory.policies.registry import DISPATCH_PLANNERS

OPUS = "claude-opus-5-5"
AGENT = f"agent-{OPUS}-with-family_batch"
HEADINGS = (
    "## 1. What was measured",
    "## 2. The small plant",
    "## 3. The large plant",
    "## 4. What Claude changed",
    "## 5. Shadow mode",
    "## 6. Cost",
    "## 7. Limits",
    "## 8. How to reproduce",
)


def result(config, who, seed, profit, on_time=80.0, fill=60.0):
    """A result.json as the harness writes it, with the fields the report reads."""
    machines = {"M01": {}} if config == "small" else {"M01": {}, "M02": {}}
    data = {
        "config": config,
        "seed": seed,
        "who": who,
        "model": None,
        "planner": who.removeprefix("planner-"),
        "paid": False,
        "ticks": 50,
        "ticks_completed": 50,
        "complete": True,
        "stop_reason": None,
        "metrics": {
            "profit": profit,
            "penalties": 100.0 * seed,
            "orders_placed": 10,
            "on_time_delivery_pct": on_time,
            "mean_lateness_ticks": None,
            "fill_rate_pct": fill,
            "utilization_pct": 50.0,
            "changeover_ticks": 3.0,
            "downtime_ticks": 1,
            "repairs": 2,
            "claude_changes": dict.fromkeys(CHANGE_KINDS, 0),
            "groups": {"G1": {}},
            "machines": machines,
        },
        "tokens": None,
        "cost": 0.0,
        "commit": "aaaaaaaaaa",
        "uncommitted_changes": False,
        "finished_at": "2026-12-22T06:00:00+00:00",
    }
    if who.startswith("planner-"):
        return data
    data["metrics"]["claude_changes"]["move_job"] = 7
    return data | {
        "model": OPUS,
        "paid": True,
        "planner": "family_batch",
        "tokens": {"requests": 12, "largest_prompt": 1500},
        "cost": 0.5,
        "failed_turns": 0,
        "driver": "family_batch" if who.startswith("shadow-") else None,
        "comparison": {"ticks": 50, "unchanged_pct": 26.0, "refused": 0},
        "commit": "bbbbbbbbbb",
    }


class ReportTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name) / "runs"
        self.out = Path(folder.name) / "docs" / "evaluation.md"
        self.store(result("small", "planner-family_batch", 0, 1000.0))
        self.store(result("small", "planner-family_batch", 1, 3000.0))
        self.store(result("small", "planner-first_come", 0, 500.0))
        self.store(result("small", "planner-first_come", 1, 9000.0))
        self.store(result("large", "planner-family_batch", 0, 10_000.0))
        self.store(result("large_no_stock", "planner-family_batch", 0, 40_000.0, fill=0.0))

    def store(self, data):
        folder = self.runs / f"{data['config']}__{data['who']}__seed{data['seed']}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "result.json").write_text(json.dumps(data))

    def report(self):
        write_report(self.runs, self.out)
        return self.out.read_text()

    def assert_in_order(self, text, *parts):
        places = [text.find(part) for part in parts]
        self.assertNotIn(-1, places)
        self.assertEqual(places, sorted(places))

    def test_every_section_with_its_numbers_and_commands(self):
        self.store(result("small", AGENT, 0, 1500.0))
        self.store(result("large", f"shadow-{OPUS}-vs-family_batch", 0, 77_777.0))
        text = self.report()
        for heading in HEADINGS:
            self.assertIn(heading, text)
        self.assertIn("Claude's row is one run: an example, not proof of a gain.", text)
        self.assert_in_order(  # each table's rows, the highest profit first
            text,
            "| `family_batch` with Claude's review | 0 | $1,500 | 80.0% |",
            "| `family_batch` alone | 0 | $1,000 | 80.0% |",
            "| `first_come` alone | 0 | $500 | 80.0% |",
            "| `first_come` alone | 0-1 | 2 | $4,750 | $500 | $9,000 | 80.0% |",
            "| `family_batch` alone | 0-1 | 2 | $2,000 | $1,000 | $3,000 | 80.0% |",
        )
        best = "`first_come` had the highest mean profit ($4,750 a run), ahead of `family_batch`"
        self.assertIn(best, text)
        self.assertIn("Of those runs, 1 made more than the $1,500", text)
        usual = "$0 in penalties, against $50 a run over all its seeds, so a review had less than"
        self.assertIn(usual, text)
        self.assertIn("| small | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 26.0% (13 of 50) |", text)
        self.assertIn(f"| small | `{OPUS}` | 0 | $0.50 | $0.010 | 12 | 1,500 | 0 |", text)
        self.assertIn("git diff aaaaaaa bbbbbbb", text)
        self.assertIn(
            f"in shadow mode, where the planner alone runs the plant: `large__shadow-{OPUS}"
            "-vs-family_batch`, seed 0.",
            text,
        )
        self.assertNotIn("77,777", text)
        command = "--config configs/small.toml --who agent --planner family_batch"
        self.assertIn(f"{command} --model {OPUS} --seeds 0 --ticks 50 --paid", text)

    def test_a_comparison_says_the_opposite_when_the_numbers_do(self):
        self.store(result("small", AGENT, 0, 1500.0, on_time=90.0, fill=50.0))
        text = self.report()
        self.assertIn("$1,000 for `family_batch` alone on the same orders ($500 more)", text)
        self.assertIn(
            "- Against `family_batch` alone: $500 more profit ($1,500 against $1,000); better on "
            "on-time delivery (90.0% against 80.0%); worse on fill rate (50.0% against 60.0%).",
            text,
        )
        self.store(result("small", AGENT, 0, 400.0, on_time=70.0, fill=70.0))
        text = self.report()
        self.assertIn("$1,000 for `family_batch` alone on the same orders ($600 less)", text)
        self.assertIn("$600 less profit ($400 against $1,000); better on fill rate", text)
        self.assertIn("worse on on-time delivery (70.0% against 80.0%).", text)

    def test_only_whole_runs_on_the_default_model_are_reported(self):
        self.store(result("small", AGENT, 0, 1500.0) | {"complete": False})
        self.store(result("small", "planner-earliest_due", 0, 11_111.0) | {"ticks": 12})
        haiku = {"model": "claude-haiku-5-5", "who": "agent-claude-haiku-5-5-with-family_batch"}
        self.store(result("small", AGENT, 0, 22_222.0) | haiku)
        self.store(result("large", AGENT, 0, 33_333.0) | {"paid": False})
        self.store(result("small", "planner-other", 0, 44_444.0))
        text = self.report()
        self.assertIn(f"- Left out, incomplete: `small__{AGENT}`, seed 0.", text)
        self.assertIn("not 50 ticks long: `small__planner-earliest_due`, seed 0.", text)
        self.assertIn(f"another model or planner than the default: `small__{haiku['who']}`", text)
        self.assertIn(f"by a stand-in for Claude: `large__{AGENT}`, seed 0.", text)
        self.assertIn("a planner this report doesn't cover: `small__planner-other`", text)
        self.assertIn("This report has no run of Claude's review on this plant.", text)
        for profit in ("$1,500", "$11,111", "$22,222", "$33,333", "$44,444"):
            self.assertNotIn(profit, text)

    def test_planners_on_other_seeds_are_not_compared(self):
        for seed in (0, 1):
            self.store(result("small", AGENT, seed, 1500.0))
        self.store(result("small", "planner-earliest_due", 0, 50.0))
        text = self.report()
        self.assertIn("Against `first_come` alone", text)
        self.assertNotIn("Against `earliest_due` alone", text)
        self.assertNotIn("had the highest mean profit", text)

    def test_the_large_plant_with_no_stock_is_a_row_of_its_table(self):
        self.store(result("large", AGENT, 0, 20_000.0))
        text = self.report()
        self.assertNotIn("The large_no_stock plant", text)
        self.assertIn("| `family_batch` alone, no stock kept | 0 | $40,000 |", text)
        self.assertIn(
            "`family_batch` alone made $40,000, against $10,000 with stock ($30,000 more)", text
        )
        self.assertIn("more than any other row", text)
        self.assertNotIn("The likely main reason", text)  # on-time delivery is the same
        self.assertIn("It turned away every stock customer: its fill rate was 0.0%.", text)
        self.assertIn("This report has no run of Claude's review with this setting.", text)
        row = result("large_no_stock", "planner-family_batch", 0, 40_000.0, on_time=95.0, fill=0.0)
        self.store(row)
        reason = "ship on time: 95.0%, against 80.0% for `family_batch` alone."
        self.assertIn(reason, self.report())
        self.store(result("large_no_stock", "planner-family_batch", 0, 5000.0, fill=20.0))
        text = self.report()
        self.assertIn("$5,000, against $10,000 with stock ($5,000 less). Its fill rate", text)
        self.assertNotIn("more than any other row", text)
        self.assertNotIn("turned away every", text)
        self.assertNotIn("rules help", text)
        for folder in self.runs.glob("large__*"):
            shutil.rmtree(folder)
        text = self.report()
        self.assertIn("`family_batch` alone made $5,000. Its fill rate", text)
        self.assertNotIn("rules help", text)

    def test_with_no_run_on_claude(self):
        text = self.report()
        for heading in HEADINGS:
            self.assertIn(heading, text)
        self.assertIn("This report has no run of Claude's review on this plant.", text)
        self.assertIn("This report has no run on Claude.", text)
        self.assertNotIn("--who agent", text)

    def test_the_command_writes_the_same_bytes_twice_and_needs_a_run(self):
        self.store(result("small", AGENT, 0, 1500.0))
        written = []
        for _ in range(2):
            self.assertEqual(self.command(self.runs), 0)
            written.append(self.out.read_bytes())
        self.assertEqual(*written)
        self.assertIn("No stored run is left out.", self.out.read_text())
        with self.assertRaises(NoRuns):
            write_report(self.runs / "none", self.out)
        self.assertEqual(self.command(self.runs / "none"), 1)

    def command(self, runs):
        quiet = io.StringIO()
        with (
            contextlib.redirect_stdout(quiet),
            contextlib.redirect_stderr(quiet),
            self.assertRaises(SystemExit) as done,
        ):
            main(["report", "--runs", str(runs), "--out", str(self.out)])
        return done.exception.code

    def test_every_planner_and_kind_of_change_has_its_words(self):
        self.assertEqual(set(PLANNER_WORDS), set(DISPATCH_PLANNERS))
        self.assertEqual(tuple(CHANGE_WORDS), CHANGE_KINDS)


if __name__ == "__main__":
    unittest.main()
