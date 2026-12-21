"""Smoke tests for the complex plant, configs/complex.toml: the agent and the rules run it."""

import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage

from digital_factory.v1.agent.control import MACHINE_WORDS, load_system_instruction
from digital_factory.v1.evaluation.harness import RunSpec, run_agent, run_rule
from digital_factory.v1.plant.config import DEFAULT_CONFIG_PATH, load
from digital_factory.v1.plant.emulated import EmulatedPlant
from digital_factory.v1.policies.rules import POLICIES
from tests.v1.test_agent import ScriptedChatModel, tool_call

COMPLEX = load(DEFAULT_CONFIG_PATH.parent / "complex.toml")
HAIKU = "claude-haiku-5-5"


class TestComplexPlant(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name)

    def test_a_scripted_agent_run_writes_its_result(self):
        start = {"order_id": "J1", "qty": 4, "product": "B", "machine": "M3"}
        llm = ScriptedChatModel(
            replies=[
                tool_call("start_job", start),
                AIMessage("Started 4 B on M3."),
                AIMessage("Waiting."),
                AIMessage("Waiting."),
            ]
        )

        outcome = run_agent(RunSpec(COMPLEX, 0, 3), HAIKU, runs_dir=self.runs, llm=llm)

        folder = self.runs / f"complex__agent-{HAIKU}__seed0"
        result = json.loads((folder / "result.json").read_text())
        self.assertEqual(result, outcome.result)
        self.assertEqual((result["ticks_completed"], result["complete"]), (3, True))
        self.assertEqual(result["metrics"]["refused_actions"], 0)
        # The job's 4 units sat on M3 (capacity 12) through all 3 ticks.
        self.assertAlmostEqual(result["metrics"]["machines"]["M3"]["utilization_pct"], 100 / 3)

    def test_the_rules_run_it_on_every_machine_without_refused_actions(self):
        results = {
            name: run_rule(RunSpec(COMPLEX, 0, 24), name, runs_dir=self.runs).result["metrics"]
            for name in POLICIES
        }

        for name, metrics in results.items():
            self.assertEqual(metrics["refused_actions"], 0, name)
        self.assertEqual(results["idle"]["profit"], -24 * COMPLEX.running_cost_per_tick)
        for name in ("max_production", "match_forecast"):
            finished = {m: work["units_finished"] for m, work in results[name]["machines"].items()}
            self.assertTrue(finished["M2"] > 0 and finished["M3"] > 0, (name, finished))
        self.assertGreater(results["max_production"]["machines"]["M1"]["units_finished"], 0)

    def test_claude_reads_of_the_machines_in_the_plural(self):
        instruction = load_system_instruction(EmulatedPlant(COMPLEX, seed=0))
        simple = load_system_instruction(EmulatedPlant(seed=0))

        self.assertIn("while keeping its machines running", instruction)
        self.assertIn("repair the machines before they fail", instruction)
        self.assertIn("repair the machine before it fails", simple)
        for placeholder in MACHINE_WORDS:
            self.assertNotIn(placeholder, instruction + simple)


if __name__ == "__main__":
    unittest.main()
