"""Tests for the evaluation harness and the budget guard.

They never call Claude: agent runs use the scripted stand-in model, and the
token arithmetic uses the mocked API. Every run writes to a temporary folder.
"""

import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage

from digital_factory.v1.agent.control import FactoryAgent, make_claude
from digital_factory.v1.agent.tools import PlantTools
from digital_factory.v1.agent.usage import RequestUsage
from digital_factory.v1.evaluation import budget
from digital_factory.v1.evaluation.harness import RunSpec, run_agent
from digital_factory.v1.plant.config import DEFAULT_CONFIG_PATH, load
from digital_factory.v1.plant.emulated import EmulatedPlant
from tests.v1.test_agent import MockClaudeAPI, ScriptedChatModel
from tests.v1.test_autopilot import FlakyChatModel

HAIKU, OPUS = "claude-haiku-5-5", "claude-opus-5-5"
SIMPLE = load(DEFAULT_CONFIG_PATH)


class UsageAPI(MockClaudeAPI):
    """The mocked API, reporting known token counts the way the real one does."""

    # As a reply starts: the input counts, and the first output token.
    usage = {
        "input_tokens": 1_000,
        "cache_creation_input_tokens": 2_000,
        "cache_read_input_tokens": 120_000,
        "cache_creation": {"ephemeral_5m_input_tokens": 1_500, "ephemeral_1h_input_tokens": 500},
        "output_tokens": 1,
    }
    # As it ends: cumulative totals, with the compaction step that ran first.
    delta_usage = {
        "input_tokens": 1_000,
        "cache_creation_input_tokens": 2_000,
        "cache_read_input_tokens": 120_000,
        "output_tokens": 400,
        "iterations": [
            {
                "type": "compaction",
                "input_tokens": 90_000,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 3_000,
            },
            {
                "type": "message",
                "input_tokens": 1_000,
                "cache_creation_input_tokens": 2_000,
                "cache_read_input_tokens": 120_000,
                "output_tokens": 400,
            },
        ],
    }


class TestTokenAccounting(unittest.TestCase):
    def test_each_request_is_counted_once_and_priced_on_its_own(self):
        expected = [
            RequestUsage(90_000, 0, 0, 3_000, compaction=True),
            RequestUsage(1_000, 2_000, 120_000, 400, cache_write_1h=500),
        ]
        for streamed in (True, False):
            with self.subTest(streamed=streamed):
                api = UsageAPI([[{"type": "text", "text": "Waiting."}]])
                llm = make_claude(HAIKU, api_key="mock-key", http_client=api.client())
                agent = FactoryAgent(PlantTools(EmulatedPlant(seed=0)), "Manage.", llm=llm)
                if streamed:
                    list(agent.stream_message("Go"))
                else:
                    agent.send_message("Go")
                self.assertEqual(agent.usage, expected)

        # Haiku: the reply's prompt (123,000 tokens) is past 100,000, the
        # compaction's (90,000) is not. A 1-hour cache write costs twice the input.
        reply = 1_000 * 0.50 + 1_500 * 0.625 + 500 * 1.00 + 120_000 * 0.05 + 400 * 2.50
        compaction = 90_000 * 0.10 + 3_000 * 0.50
        self.assertAlmostEqual(budget.cost(HAIKU, expected), (reply + compaction) / 1e6)
        reply = 1_000 * 4 + 1_500 * 5 + 500 * 8 + 120_000 * 0.20 + 400 * 20
        compaction = 90_000 * 4 + 3_000 * 20
        self.assertAlmostEqual(budget.cost(OPUS, expected), (reply + compaction) / 1e6)


class TestHarness(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name)
        self.ledger = self.runs / "ledger.jsonl"

    def test_guard_refuses_a_run_that_would_pass_the_ceiling(self):
        earlier = budget.LedgerEntry("earlier", OPUS, 72, 40, False, "stopped", {}, 45.0, False)
        budget.record(self.ledger, earlier)

        with self.assertRaises(budget.Refused):
            budget.check(OPUS, 72, self.ledger)  # $45.00 spent + $6.00 estimate
        self.assertAlmostEqual(budget.check(OPUS, 12, self.ledger).estimate, 1.00)
        self.assertAlmostEqual(budget.check(HAIKU, 72, self.ledger).estimate, 0.25)
        with self.assertRaises(budget.Refused):
            budget.check("claude-unpriced-1", 1, self.ledger)

    def test_guard_lets_a_run_pass_its_estimate_but_not_the_ceiling(self):
        guard = budget.check(OPUS, 72, self.ledger)  # nothing spent, $6.00 estimate
        tick = RequestUsage(input=0, cache_write=0, cache_read=0, output=1_000_000)  # $20.00

        self.assertIsNone(guard.stop_reason([tick]))  # $20.00: over the estimate, still running
        reason = guard.stop_reason([tick, tick])  # $40.00, and the next tick could cost $20.00
        self.assertIn("ceiling", reason)
        with self.assertRaises(budget.Refused):
            run_agent(RunSpec(SIMPLE, 0, 3), OPUS, runs_dir=self.runs)  # without paid

    def test_scripted_agent_run_writes_its_result_at_no_cost(self):
        llm = ScriptedChatModel(replies=[AIMessage("Waiting.") for _ in range(3)])

        outcome = run_agent(RunSpec(SIMPLE, 0, 3), HAIKU, runs_dir=self.runs, llm=llm)

        folder = self.runs / f"simple__agent-{HAIKU}__seed0"
        result = json.loads((folder / "result.json").read_text())
        self.assertEqual(result, outcome.result)
        self.assertEqual((result["ticks_completed"], result["complete"]), (3, True))
        self.assertEqual(result["metrics"]["ticks"], 3)
        self.assertEqual(result["metrics"]["running_cost"], 900.0)
        self.assertEqual((result["cost"], result["paid"]), (0.0, False))
        self.assertTrue((folder / "plant.db").exists())
        self.assertFalse(self.ledger.exists())

    def test_fallback_ticks_are_recorded_and_three_in_a_row_stop_the_agent(self):
        llm = FlakyChatModel(replies=[AIMessage("Waiting.") for _ in range(2)], fail=[2])
        result = run_agent(RunSpec(SIMPLE, 0, 3), HAIKU, runs_dir=self.runs, llm=llm).result
        self.assertEqual((result["ticks_completed"], result["fallback_ticks"]), (2, 1))
        self.assertEqual((result["complete"], result["fallback"]), (True, "match_forecast"))

        llm = ScriptedChatModel(replies=[AIMessage("Waiting.")])  # ticks 2 on fail
        result = run_agent(RunSpec(SIMPLE, 1, 6), HAIKU, runs_dir=self.runs, llm=llm).result
        self.assertEqual((result["ticks_completed"], result["fallback_ticks"]), (1, 3))
        self.assertEqual(
            (result["complete"], result["stop_reason"]),
            (False, "the agent failed 3 ticks in a row"),
        )
        self.assertEqual(result["metrics"]["ticks"], 6)  # the plant ticked on to the last tick

    def test_a_finished_run_is_skipped(self):
        spec = RunSpec(SIMPLE, 1, 2)
        llm = ScriptedChatModel(replies=[AIMessage("Waiting.") for _ in range(2)])
        first = run_agent(spec, HAIKU, runs_dir=self.runs, llm=llm)

        idle = ScriptedChatModel(replies=[])  # fails if it is asked anything
        again = run_agent(spec, HAIKU, runs_dir=self.runs, llm=idle)

        self.assertFalse(first.skipped)
        self.assertTrue(again.skipped)
        self.assertEqual(again.result, first.result)
        self.assertEqual(idle.calls, [])


if __name__ == "__main__":
    unittest.main()
