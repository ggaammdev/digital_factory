"""Tests for the evaluation report, on a small synthetic runs folder: nothing here reads the real
runs or calls Claude."""

import contextlib
import io
import json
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
from digital_factory.policies.planners import PLANNERS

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
        "ticks": 4,
        "ticks_completed": 4,
        "complete": True,
        "stop_reason": None,
        "metrics": {
            "profit": profit,
            "orders_placed": 10,
            "on_time_delivery_pct": on_time,
            "mean_lateness_ticks": None,
            "fill_rate_pct": fill,
            "utilization_pct": 50.0,
            "changeover_ticks": 3.0,
            "downtime_ticks": 1,
            "repairs": 2,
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
    return data | {
        "model": OPUS,
        "planner": "family_batch",
        "tokens": {"requests": 12, "largest_prompt": 1500},
        "cost": 0.5,
        "failed_turns": 0,
        "driver": "family_batch" if who.startswith("shadow-") else None,
        "comparison": {
            "ticks": 4,
            "unchanged_pct": 25.0,
            "changes": dict.fromkeys(CHANGE_KINDS, 0) | {"move_job": 7},
            "refused": 0,
        },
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
        self.store(result("large", "planner-family_batch", 0, 10_000.0))
        self.store(result("large_no_stock", "planner-family_batch", 0, 40_000.0, fill=0.0))

    def store(self, data):
        folder = self.runs / f"{data['config']}__{data['who']}__seed{data['seed']}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "result.json").write_text(json.dumps(data))

    def report(self):
        write_report(self.runs, self.out)
        return self.out.read_text()

    def test_every_section_with_its_numbers_and_commands(self):
        self.store(result("small", AGENT, 0, 1500.0))
        self.store(result("large", f"shadow-{OPUS}-vs-family_batch", 0, 77_777.0))
        text = self.report()
        for heading in HEADINGS:
            self.assertIn(heading, text)
        self.assertIn("Claude's row is one run: an example, not proof of a gain.", text)
        self.assertIn("| `family_batch` alone | 0-1 | 2 | $2,000 | $1,000 | $3,000 | 80.0% |", text)
        self.assertIn("Of those runs, 1 made more than the $1,500", text)
        self.assertIn("| small | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 25.0% (1 of 4) |", text)
        self.assertIn(f"| small | `{OPUS}` | 0 | $0.50 | $0.125 | 12 | 1,500 | 0 |", text)
        self.assertIn("git diff aaaaaaa bbbbbbb", text)
        self.assertIn("Left out: 1 run in shadow mode.", text)
        self.assertNotIn("77,777", text)
        command = "--config configs/small.toml --who agent --planner family_batch"
        self.assertIn(f"{command} --model {OPUS} --seeds 0 --ticks 4 --paid", text)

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

    def test_the_large_plant_with_no_stock_is_a_row_of_its_table(self):
        self.store(result("large", AGENT, 0, 20_000.0))
        text = self.report()
        self.assertNotIn("The large_no_stock plant", text)
        self.assertIn("| `family_batch` alone, no stock kept | 0 | $40,000 |", text)
        self.assertIn("4 ticks, more than any other row", text)
        self.assertIn("It turned away every stock customer: its fill rate was 0.0%.", text)
        self.assertIn("Claude's review was not run with this setting.", text)
        self.store(result("large_no_stock", "planner-family_batch", 0, 5000.0, fill=20.0))
        text = self.report()
        self.assertNotIn("more than any other row", text)
        self.assertNotIn("turned away every", text)

    def test_with_no_run_on_claude(self):
        text = self.report()
        for heading in HEADINGS:
            self.assertIn(heading, text)
        self.assertIn("Claude's review was not run on this plant.", text)
        self.assertIn("No run on Claude is stored.", text)
        self.assertNotIn("--who agent", text)

    def test_the_command_writes_the_same_bytes_twice_and_needs_a_run(self):
        self.store(result("small", AGENT, 0, 1500.0))
        written = []
        for _ in range(2):
            self.assertEqual(self.command(self.runs), 0)
            written.append(self.out.read_bytes())
        self.assertEqual(*written)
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
        self.assertEqual(set(PLANNER_WORDS), set(PLANNERS))
        self.assertEqual(tuple(CHANGE_WORDS), CHANGE_KINDS)


if __name__ == "__main__":
    unittest.main()
