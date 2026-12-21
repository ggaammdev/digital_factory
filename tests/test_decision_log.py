"""Tests for the decision log: a decision read back as recorded, one row per (tick, who), and
the table beside the plant's history in one file."""

import os
import tempfile
import unittest
from pathlib import Path

from digital_factory.decision_log import DecisionLog, DecisionRecord, action_entry
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.history import SCHEMA_VERSION, History, schema_version
from digital_factory.plant.interface import Action, ActionResult
from digital_factory.plant.summary import summarize

ROOT = Path(__file__).resolve().parents[1]


class TestDecisionLog(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.path = os.path.join(folder.name, "plant.db")
        self.plant = EmulatedPlant(load(ROOT / "configs" / "small.toml"), seed=1)
        self.state = summarize(self.plant.snapshot(), self.plant.forecast(), self.plant.config)

    def test_a_recorded_decision_reads_back_with_its_json_decoded(self):
        log = DecisionLog(self.path)
        move = Action("move_job", {"job": "J1", "machine": "M02", "position": 0})
        refused = ActionResult(ok=False, message="No job J1.")
        log.record(
            DecisionRecord(
                who="agent:claude-haiku-5-5",
                mode="shadow",
                tick=0,
                state=self.state,
                prompt="Review this tick's schedule.",
                reads=("get_overview", "get_machine"),
                actions=(action_entry(move, refused, applies_actions=False),),
                settings={"stock_cover": {"F002": 6, "F004": 8}},
                note="Nothing worth changing.",
            )
        )

        (row,) = log.read()
        self.assertRegex(row.pop("created_at"), r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
        self.assertEqual(
            row,
            {
                "tick": 0,
                "who": "agent:claude-haiku-5-5",
                "mode": "shadow",
                "prompt": "Review this tick's schedule.",
                "state": self.state,
                "reads": ["get_overview", "get_machine"],
                "actions": [
                    {
                        "kind": "move_job",
                        "args": {"job": "J1", "machine": "M02", "position": 0},
                        "ok": False,
                        "message": "No job J1.",
                        "applied": False,
                    }
                ],
                "settings": {"stock_cover": {"F002": 6, "F004": 8}},
                "note": "Nothing worth changing.",
            },
        )
        with self.assertRaises(ValueError):
            log.record(DecisionRecord(who="planner:x", mode="fallback", tick=0, state={}))

    def test_a_second_record_at_the_same_tick_and_decider_replaces_the_first(self):
        log = DecisionLog(self.path)
        for who, note in (("planner:first_come", "First."), ("agent:m", "Claude's review.")):
            log.record(DecisionRecord(who=who, mode="closed-loop", tick=3, state={}, note=note))
        log.record(DecisionRecord(who="planner:first_come", mode="planner", tick=3, state={}))
        log.record(DecisionRecord(who="planner:first_come", mode="planner", tick=2, state={}))

        rows = [(row["tick"], row["who"], row["mode"], row["note"]) for row in log.read()]
        self.assertEqual(
            rows,
            [
                (2, "planner:first_come", "planner", ""),
                (3, "agent:m", "closed-loop", "Claude's review."),
                (3, "planner:first_come", "planner", ""),
            ],
        )
        self.assertEqual(log.read()[0]["prompt"], None)

    def test_the_decisions_and_the_history_share_one_file_opened_in_either_order(self):
        for first in ("decisions", "history"):
            path = os.path.join(self.folder, f"{first}-first.db")
            if first == "history":
                History(path)
            log = DecisionLog(path)
            log.record(DecisionRecord(who="planner:x", mode="planner", tick=0, state=self.state))
            history = History(path)  # a second opening changes nothing
            plant = EmulatedPlant(self.plant.config, seed=3, history=history)
            plant.tick()

            self.assertEqual(schema_version(path), SCHEMA_VERSION)
            self.assertEqual(len(log.read()), 1)
            self.assertEqual(history.run_info()["seed"], "3")
        # Nothing was renamed to a backup.
        self.assertEqual(
            sorted(os.listdir(self.folder)), ["decisions-first.db", "history-first.db"]
        )


if __name__ == "__main__":
    unittest.main()
