"""Tests for the evaluation report.

They build a tiny runs folder of synthetic `result.json` files in a temporary
folder, so they never depend on the real (git-ignored) `runs/` and never call
Claude.
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from digital_factory.v1.evaluation.__main__ import main
from digital_factory.v1.evaluation.report import Run, provenance, write_report

MODEL = "claude-test"
HEADINGS = (
    "## 1. What was measured",
    "## 2. The simple plant",
    "## 3. The complex plant",
    "## 4. Shadow mode",
    "## 5. Cost",
    "## 6. Limits",
    "## 7. How to reproduce",
)


def machine(downtime=0, changeovers=0):
    return {
        "capacity": 10,
        "units_finished": 20,
        "utilization_pct": 50.0,
        "repairs": 1,
        "repair_cost": 200.0,
        "changeovers": changeovers,
        "downtime_ticks": downtime,
    }


def result(config, who, seed, profit, **fields):
    """A result.json as the harness writes it, with the fields the report reads."""
    several = config == "complex"
    machines = {"M1": machine(1, 2), "M2": machine(2, 0)} if several else {"line": machine()}
    data = {
        "config": config,
        "seed": seed,
        "who": who,
        "model": None if who.startswith("rule-") else MODEL,
        "paid": not who.startswith("rule-"),
        "ticks": 4,
        "ticks_completed": 4,
        "fallback_ticks": 0,
        "complete": True,
        "stop_reason": None,
        "metrics": {
            "profit": profit,
            "met_demand_pct": 80.0,
            "line_utilization_pct": 50.0,
            "average_stock": 1.5,
            "repairs": 2,
            "refused_actions": 0,
            "products": {"A": {}, "B": {}} if several else {"unit": {}},
            "machines": machines,
        },
        "tokens": {"requests": 10, "largest_prompt": 1_500},
        "cost": 0.0,
        "compaction": False,
        "driver": None,
        "comparison": None,
        "fallback": None if who.startswith("rule-") else "match_forecast",
        "commit": "abc1234",
        "uncommitted_changes": False,
        "finished_at": "2026-12-21T06:00:00+00:00",
    }
    data.update(fields)
    return data


def tick(number, agent_a, driver_a, note="Started A."):
    return {
        "tick": number,
        "agent": {"A": agent_a, "B": 0},
        "driver": {"A": driver_a, "B": 0},
        "difference": abs(agent_a - driver_a),
        "note": note,
    }


COMPARISON = {
    "agent": f"agent:{MODEL}",
    "driver": "rule:match_forecast",
    "ticks": 4,
    "same_pct": 25.0,
    "mean_abs_difference": 1.25,
    "agent_actions": 6,
    "refused": 1,
    "largest": [tick(2, 9, 1, "Fill | M1\nnow."), tick(0, 4, 2)],
    "by_tick": [tick(0, 4, 2), tick(1, 3, 3), tick(2, 9, 1, "Fill | M1\nnow."), tick(3, 2, 1)],
}

RUNS = {
    # The agent beats match_forecast on seed 0 and loses to it on seed 1.
    "simple__agent-claude-test__seed0": result(
        "simple", "agent-claude-test", 0, 1_234.5, cost=1.25
    ),
    "simple__agent-claude-test__seed1": result("simple", "agent-claude-test", 1, 100.0, cost=1.0),
    "simple__rule-match_forecast__seed0": result("simple", "rule-match_forecast", 0, 900.0),
    "simple__rule-match_forecast__seed1": result("simple", "rule-match_forecast", 1, 400.0),
    "simple__rule-match_forecast__seed2": result("simple", "rule-match_forecast", 2, 500.0),
    "complex__agent-claude-test__seed0": result(
        "complex",
        "agent-claude-test",
        0,
        3_000.0,
        cost=0.5,
        complete=False,
        ticks_completed=2,
        stop_reason="the agent failed 3 ticks in a row",
    ),
    "complex__rule-match_forecast__seed0": result("complex", "rule-match_forecast", 0, 2_000.0),
    "complex__shadow-claude-test-vs-match_forecast__seed0": result(
        "complex",
        "shadow-claude-test-vs-match_forecast",
        0,
        2_000.0,
        cost=0.75,
        driver="match_forecast",
        comparison=COMPARISON,
        fallback=None,
        finished_at="2026-12-21T07:30:00+00:00",
    ),
}


class ReportTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.runs = self.folder / "runs"
        for name, data in RUNS.items():
            (self.runs / name).mkdir(parents=True)
            (self.runs / name / "result.json").write_text(json.dumps(data))
        (self.runs / "ledger.jsonl").write_text('{"cost": 987.65}\n')  # never read
        self.out = self.folder / "docs" / "evaluation.md"

    def report(self):
        write_report(self.runs, self.out)
        return self.out.read_text()

    def test_writes_every_section_with_the_numbers(self):
        text = self.report()
        for heading in HEADINGS:
            self.assertIn(heading, text)
        self.assertIn("$1,234.50", text)  # the agent's profit on seed 0
        self.assertIn("$667.25", text)  # its mean on the simple plant
        self.assertIn("$600.00", text)  # match_forecast's mean on all three seeds
        self.assertIn("$650.00", text)  # and on the agent's two
        self.assertIn("| 0 | 4 | 25.0% | 1.25 | 6 | 1 | $2,000.00 |", text)
        self.assertIn("Fill \\| M1 now.", text)  # a note in a table, on one line
        self.assertIn("Total cost of the 4 runs on Claude in this report: $3.50.", text)
        self.assertIn("stopped: the agent failed 3 ticks in a row", text)
        self.assertIn("The runs finished on 2026-12-21, between 06:00 and 07:30 UTC.", text)
        self.assertIn("`abc1234`", text)
        self.assertNotIn("987.65", text)  # nothing from the ledger
        self.assertIn(
            "run --config configs/simple.toml --who agent --seeds 0-1 --ticks 4 "
            f"--model {MODEL} --paid",
            text,
        )

    def test_a_rule_that_beats_the_agent_is_reported(self):
        text = self.report()
        self.assertIn(
            "`match_forecast` made more profit than the agent on seed 1, by $300.00; "
            "the agent made more on seed 0, by $334.50.",
            text,
        )
        self.assertIn("The agent made more profit than every rule on 1 of its 2 seeds.", text)

    def test_the_same_runs_give_the_same_bytes(self):
        write_report(self.runs, self.out)
        first = self.out.read_bytes()
        write_report(self.runs, self.out)
        self.assertEqual(first, self.out.read_bytes())

    def test_command_line(self):
        out = self.folder / "elsewhere.md"
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as done:
                main(["report", "--runs", str(self.runs), "--out", str(out)])
        self.assertEqual(done.exception.code, 0)
        self.assertEqual(out.read_text(), self.report())
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as done:
                main(["report", "--runs", str(self.folder / "none"), "--out", str(out)])
        self.assertEqual(done.exception.code, 1)

    def test_runs_that_record_no_commit_are_named(self):
        runs = [
            Run("a", {"commit": "abc1234", "uncommitted_changes": False}),
            Run("b", {}),  # stored before runs recorded their commit
        ]
        text = provenance(runs)
        self.assertIn("`abc1234` (1 run), and 1 run record none", text)


if __name__ == "__main__":
    unittest.main()
