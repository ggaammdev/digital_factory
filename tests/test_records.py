"""Tests for the tick records: those of a scripted review of the small plant, in closed-loop control
and in shadow mode, and of a planner alone. Nothing here calls Claude."""

import contextlib
import io
import json
import logging
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage

from digital_factory.evaluation.__main__ import main
from digital_factory.evaluation.harness import (
    RunSpec,
    run_agent,
    run_agent_in_shadow,
    run_planner_run,
)
from tests.test_agent import OVERLOADED, PLANNER, SMALL, ScriptedChatModel, tool_calls

KEYS = ["tick", "state", "proposed", "changes", "settings", "note", "outcome"]


class RecordsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.runs = Path(folder.name)
        logging.disable(logging.ERROR)  # a failed turn is logged as an error
        self.addCleanup(logging.disable, logging.NOTSET)

    def records(self, *options):
        """The lines the `records` command prints for the only run in the runs folder."""
        (folder,) = self.runs.glob("small__*")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as exit:
            main(["records", "--run", str(folder), *options])
        self.assertEqual(exit.exception.code, 0)
        return out.getvalue().splitlines()

    def review(self, run):
        cover = tool_calls(("set_stock_cover", {"family": "F002", "ticks": 9}))
        fine = AIMessage("Fine.")
        llm = ScriptedChatModel(replies=[cover, AIMessage("Raised it."), OVERLOADED, fine, fine])
        run(RunSpec(SMALL, 0, 4), "claude-haiku-5-5", PLANNER, self.runs, llm=llm)

    def test_a_closed_loop_run_gives_a_line_per_tick(self):
        self.review(run_agent)

        lines = self.records()

        self.assertEqual(len(lines), 4)
        self.assertTrue(all(len(line) < 40_000 for line in lines))
        first, second, *_ = records = [json.loads(line) for line in lines]
        self.assertTrue(all(list(record) == KEYS for record in records))
        self.assertEqual([record["tick"] for record in records], [0, 1, 2, 3])
        self.assertEqual({a["kind"] for a in first["proposed"]}, {"queue_job"})
        # The planner's state and settings: before its jobs, and before Claude's change.
        self.assertEqual(first["state"]["totals"]["jobs_queued"], 0)
        self.assertEqual([r["settings"]["stock_cover"]["F002"] for r in (first, second)], [6, 9])
        (change,) = first["changes"]
        self.assertEqual((change["kind"], change["applied"]), ("set_stock_cover", True))
        self.assertEqual(first["note"], "Raised it.")
        self.assertTrue(second["note"].startswith("The turn failed: overloaded"))
        self.assertLessEqual({"cash", "revenue", "orders_shipped"}, set(first["outcome"]))

        self.assertEqual(
            self.records("--out", str(self.runs / "out.jsonl"))[0][:20], "Wrote 4 tick records"
        )
        self.assertEqual((self.runs / "out.jsonl").read_text().splitlines(), lines)

    def test_a_shadow_run_s_changes_are_marked_as_not_applied(self):
        self.review(run_agent_in_shadow)

        first, second, *_ = [json.loads(line) for line in self.records()]

        (change,) = first["changes"]
        self.assertEqual((change["ok"], change["applied"]), (True, False))
        self.assertEqual([r["settings"]["stock_cover"]["F002"] for r in (first, second)], [6, 6])

    def test_a_planner_s_run_has_no_changes_and_the_planner_s_note(self):
        run_planner_run(RunSpec(SMALL, 0, 2), PLANNER, self.runs)

        records = [json.loads(line) for line in self.records()]

        self.assertEqual([record["changes"] for record in records], [[], []])
        self.assertIn("ueued", records[0]["note"])


if __name__ == "__main__":
    unittest.main()
