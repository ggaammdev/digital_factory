"""Fingerprints of what must stay byte for byte the same while nobody locks a job, so that a run
measured earlier still describes today's code: the dispatch planners' plans, and what Claude's
review is sent. Each is a SHA-256 over the text of it.

A test that fails here says that a figure in the evaluation report may no longer hold. Change a
fingerprint only together with the runs that were measured on what it stands for."""

import hashlib
import json
import unittest
from pathlib import Path

from digital_factory.agent.control import FactoryAgent
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.policies.base import PlannerSettings, planner_tick
from digital_factory.policies.planners import PLANNERS
from tests.test_agent import ScriptedChatModel
from tests.test_tools import planned_tools

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PLANTS = {name: load(CONFIGS / f"{name}.toml") for name in ("small", "large")}
TICKS = 50

# Plant, planner and seed -> the planner's actions over `TICKS` ticks.
PLANS = {
    "small first_come 0": "250dbd8d18fa0690f9fc55b953d237aa9258ca8f35f891134b9210cd65fc6fc3",
    "small first_come 1": "92dbfe73f46572647cd236ebe2b2fa896ee502892bec133396e2280f5f32e3bc",
    "small earliest_due 0": "41ff38fbe92b8ca11a05342cbedbf31fd4c2f780b1a1e2ae44c681fdf9e8091b",
    "small earliest_due 1": "9c2cc02e0c20c53badcf1838c3d34f443f3949674d108d4acec1ec156bc2e2b5",
    "small family_batch 0": "b9f616da912ef1c8a374a84f80070ed81b07db5d93eb85dee89e793c8bcc201e",
    "small family_batch 1": "dce7ec15fc78506de31489979a87d2030972edc60f1d30fc6f924b0fdddafe1b",
    "large first_come 0": "1c1992df0cd30e5a1a54349f57ca9765192addc25afb84b550bbc7f46df6139d",
    "large first_come 1": "04dd28535d30e67b4c711348c58a34b1ad74c0f760827dffbca0b639d7768adb",
    "large earliest_due 0": "6403bd78a8474cc651339874822315a9c233bb5f535327d5a4188451107f5495",
    "large earliest_due 1": "d82a78a39fada2e67e42ea799df82c750afaebf16596fff62ec121e9746eb07c",
    "large family_batch 0": "6b97dfb3532bf6f3a7864891139f13163d0907c39e9c0e89b04850644632b491",
    "large family_batch 1": "bd90d26707afe0e5736433be34562aa082679dc8a551b1449c4ac011f9d5adc2",
}

# Plant -> the review's system instruction, and its tools: name, description and arguments.
INSTRUCTIONS = {
    "small": "d519870fb03d2eea6ff7c75c60a7b21c0a592326bbd2cc321b72275b8f87f8cd",
    "large": "4c24ffa0010f847701efe1707f6045209a492c49ea1ebaebb5faadafc1c1d982",
}
TOOLS = {
    "small": "d9deb3c7f25fdc5b91e26ed926f9c685dbb4409471e2e008b74a6e4b86b145eb",
    "large": "e3178918605e8284c04fa1204112a4fd33369a30bc8317c696a1ae0c34204f51",
}

# Plant -> (the ticks the default planner ran it for, the calls made then, their answers).
ANSWERS = {
    "small": (
        20,
        (
            ("get_overview", {}),
            ("find_orders", {}),
            ("find_orders", {"status": "rush", "family": "F001"}),
            ("get_machine", {"machine": "M04"}),
            ("get_family", {"family": "F002"}),
            ("get_family", {"family": "F003"}),
            ("move_job", {"job": "J54", "machine": "M03", "position": 0}),
            ("move_job", {"job": "J43", "machine": "M03", "position": 0}),  # running: refused
            ("hold_job", {"job": "J55"}),
            ("get_overview", {}),
            ("release_job", {"job": "J55"}),
            ("repair_machine", {"machine": "M04"}),
            ("set_stock_cover", {"family": "F002", "ticks": 24}),
            ("get_family", {"family": "F002"}),
            ("get_overview", {}),
        ),
        "b5d3df978ed70115632056d898285796ca761653a30b301fa4e1c4a1cc07b64c",
    ),
    "large": (
        5,
        (
            ("get_overview", {}),
            ("find_orders", {"status": "at_risk"}),
            ("get_machine", {"machine": "M12"}),
            ("get_family", {"family": "F036"}),
            ("move_job", {"job": "J103", "machine": "M12", "position": 0}),
            ("get_machine", {"machine": "M12"}),
        ),
        "0aae21daee56612d721e9e28449ca01a92b1aaee2c031d8bbc27da30f61cf409",
    ),
}


def fingerprint(value):
    """The SHA-256 of a value written as JSON."""
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def actions_of(config, planner, seed):
    """Every action of a planner that runs a plant alone for `TICKS` ticks, tick by tick."""
    plant, settings = EmulatedPlant(config, seed=seed), PlannerSettings.default(config)
    ticks = []
    for _ in range(TICKS):
        plan = planner_tick(plant, planner, settings)
        ticks.append([[action.kind, dict(action.args)] for action in plan.actions])
        plant.tick()
    return ticks


class TestFingerprints(unittest.TestCase):
    def test_the_dispatch_planners_plan_as_they_did(self):
        plans = {
            f"{plant} {name} {seed}": fingerprint(actions_of(config, planner, seed))
            for plant, config in PLANTS.items()
            for name, planner in PLANNERS.items()
            for seed in (0, 1)
        }
        self.assertEqual(plans, PLANS)

    def test_the_review_is_instructed_as_it_was(self):
        instructions, tools = {}, {}
        for plant, config in PLANTS.items():
            settings, llm = PlannerSettings.default(config), ScriptedChatModel(replies=[])
            agent = FactoryAgent(EmulatedPlant(config, seed=0), None, settings, None, llm)
            instructions[plant] = fingerprint(agent.system_instruction)
            tools[plant] = fingerprint([[t.name, t.description, t.args] for t in agent.lc_tools])
        self.assertEqual((instructions, tools), (INSTRUCTIONS, TOOLS))

    def test_the_review_s_tools_answer_as_they_did(self):
        for plant, (ticks, calls, expected) in ANSWERS.items():
            with self.subTest(plant=plant):
                functions = planned_tools(PLANTS[plant], ticks).functions()
                answers = [functions[name](**args) for name, args in calls]
                self.assertEqual(fingerprint(answers), expected, "\n\n".join(answers))


if __name__ == "__main__":
    unittest.main()
