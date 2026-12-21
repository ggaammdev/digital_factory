"""Tests for the evaluation harness and the budget guard: a stored planner run, its skip and the
refusal of a folder holding another run, the budget over a temporary ledger, and the command line.
Nothing here calls Claude or touches the real ledger."""

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from digital_factory.evaluation import budget
from digital_factory.evaluation.__main__ import main
from digital_factory.evaluation.harness import MismatchedRun, RunSpec, run_planner_run
from digital_factory.plant.config import load
from digital_factory.policies.planners import PLANNERS

ROOT = Path(__file__).resolve().parents[1]
SMALL = load(ROOT / "configs" / "small.toml")
FIELDS = {
    "config",
    "seed",
    "who",
    "model",
    "planner",
    "paid",
    "ticks",
    "ticks_completed",
    "complete",
    "stop_reason",
    "metrics",
    "tokens",
    "cost",
    "commit",
    "uncommitted_changes",
    "finished_at",
}


def ledger_line(model, cost, ticks=50, complete=True, stage=2):
    line = {"run": "r", "model": model, "ticks": ticks, "complete": complete, "cost": cost}
    return line if stage is None else {**line, "stage": stage}


class HarnessTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name)

    def test_a_run_is_stored_then_skipped(self):
        spec = RunSpec(SMALL, seed=0, ticks=3)
        first = run_planner_run(spec, PLANNERS["first_come"], self.runs)
        folder = self.runs / "small__planner-first_come__seed0"
        stored = json.loads((folder / "result.json").read_text())
        self.assertFalse(first.skipped)
        self.assertTrue((folder / "plant.db").exists())
        self.assertEqual(set(stored), FIELDS)
        self.assertEqual(stored["who"], "planner-first_come")
        self.assertEqual((stored["model"], stored["tokens"], stored["cost"]), (None, None, 0))
        self.assertEqual(
            (stored["paid"], stored["complete"], stored["ticks_completed"]), (False, True, 3)
        )
        self.assertEqual(stored["metrics"]["ticks"], 3)
        self.assertIn("on_time_delivery_pct", stored["metrics"])

        second = run_planner_run(spec, PLANNERS["first_come"], self.runs)
        self.assertTrue(second.skipped)
        self.assertEqual(second.result, stored)

    def test_a_folder_holding_another_run_is_refused(self):
        run_planner_run(RunSpec(SMALL, seed=0, ticks=2), PLANNERS["first_come"], self.runs)
        with self.assertRaises(MismatchedRun) as raised:
            run_planner_run(RunSpec(SMALL, seed=0, ticks=4), PLANNERS["first_come"], self.runs)
        self.assertIn("small__planner-first_come__seed0", str(raised.exception))
        self.assertIn("ticks 2", str(raised.exception))

    def test_an_interrupted_run_starts_afresh(self):
        folder = self.runs / "small__planner-earliest_due__seed1"
        folder.mkdir()
        (folder / "plant.db").write_text("left by an interrupted run")
        outcome = run_planner_run(
            RunSpec(SMALL, seed=1, ticks=2), PLANNERS["earliest_due"], self.runs
        )
        self.assertFalse(outcome.skipped)
        self.assertTrue((folder / "interrupted-1" / "plant.db").exists())
        self.assertTrue((folder / "result.json").exists())


class BudgetTest(unittest.TestCase):
    def test_the_spend_counts_every_stage_and_new_lines_are_stage_2(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Path(folder) / "ledger.jsonl"
            ledger.write_text(
                json.dumps(ledger_line("claude-opus-5-5", 20.0, 72, stage=None)) + "\n"
            )
            entry = budget.LedgerEntry("r", "claude-haiku-5-5", 12, 12, True, None, {}, 0.5, False)
            budget.record(ledger, entry)
            entries = budget.read_ledger(ledger)
            self.assertEqual(entries[-1]["stage"], 2)
            self.assertAlmostEqual(budget.spent(entries), 20.5)
            self.assertEqual(budget.spent_by_stage(entries), {1: (20.0, 1), 2: (0.5, 1)})
            budget.record(ledger, replace(entry, cost=104.6))  # $125.10 spent
            with self.assertRaises(budget.Refused):
                budget.check("claude-haiku-5-5", 12, ledger)

    def test_the_estimate_uses_the_measured_cost_once_there_is_one(self):
        opus = "claude-opus-5-5"
        stage_1 = [ledger_line(opus, 3.0, 72, stage=None)]
        self.assertAlmostEqual(budget.estimate(opus, 50, stage_1), 6.00)
        self.assertAlmostEqual(budget.estimate("claude-haiku-5-5", 12, stage_1), 0.06)
        entries = [
            *stage_1,
            ledger_line(opus, 2.0, 50),  # $0.04 a tick
            ledger_line(opus, 0.6, 12),  # $0.05 a tick: the largest
            ledger_line(opus, 9.0, 50, complete=False),
        ]
        self.assertAlmostEqual(budget.estimate(opus, 50, entries), 0.05 * 50 * 1.25)


class CommandLineTest(unittest.TestCase):
    def command(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as exit:
            main(list(args))
        return exit.exception.code, out.getvalue()

    def test_run_and_budget(self):
        with tempfile.TemporaryDirectory() as runs:
            args = ("--config", str(ROOT / "configs" / "small.toml"), "--runs-dir", runs)
            run = ("run", "--who", "family_batch", "--seeds", "0-1", "--ticks", "2", *args)
            code, out = self.command(*run)
            self.assertEqual(code, 0)
            self.assertEqual(out.count("planner-family_batch"), 3)  # two rows and a summary
            code, out = self.command(*run)
            self.assertEqual(out.count("done before: skipped"), 2)
            (Path(runs) / "ledger.jsonl").write_text(json.dumps(ledger_line("x", 1.5)) + "\n")
            code, out = self.command("budget", "--runs-dir", runs)
            self.assertEqual(code, 0)
            self.assertIn("$1.50 of $125.00 spent", out)
            self.assertIn("claude-opus-5-5: $6.00", out)


if __name__ == "__main__":
    unittest.main()
