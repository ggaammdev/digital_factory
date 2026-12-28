"""Tests for the RL planner and its training: the environment, a training of a few hundred steps,
and the planner with the policy that comes out of it. No test compares its profit with a stored
figure: another processor may round differently and settle a near-tie the other way."""

import base64
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from gymnasium.utils.env_checker import check_env
from sb3_contrib import MaskablePPO

from digital_factory.evaluation.__main__ import main as evaluation
from digital_factory.evaluation.runner import run_planner
from digital_factory.plant.config import load
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.policies.base import PlannerSettings, plan_and_apply
from digital_factory.policies.loop import ControlLoop
from digital_factory.policies.policy_files import MODELS, has_policy
from digital_factory.policies.registry import DISPATCH_PLANNERS, PLANNER_NAMES
from digital_factory.policies.rl import RLPlanner, load_policy
from digital_factory.policies.rl_network import JobPolicy, action_space, observation_space
from digital_factory.policies.sequence import HandSet, choices, decide, mean_margin
from digital_factory.training.__main__ import main as training
from digital_factory.training.env import GroupEnv, OrderSet, episode, group_configs
from digital_factory.training.person import CHANCE, asked_move
from digital_factory.training.train import Settings, _Trials, train
from tests.test_planners import one_machine_for_two_families
from tests.test_plant import ROOT, PlantTest

PLANTS = {name: load(ROOT / "configs" / f"{name}.toml") for name in ("small", "large")}
SHORT = {"steps": 256, "n_steps": 64, "batch_size": 64, "n_epochs": 2, "trial_every": 128,
         "ticks": 15, "order_sets": 2, "choosing_seeds": 2}  # fmt: skip


def untrained(seed=0):
    """An RL planner whose network is as it starts."""
    torch.manual_seed(seed)
    return RLPlanner(JobPolicy(observation_space(), action_space(), lambda _: 0.0))


def answers(planner, config):
    """What a planner chooses in ten ticks of `hand_set` running the plant."""
    plant, settings, made = EmulatedPlant(config, seed=3), PlannerSettings.default(config), []
    for _ in range(10):
        state, forecast = plant.snapshot(), plant.forecast()
        made += decide(choices(state, forecast, settings, config), planner.choose)[1]
        plan_and_apply(plant, HandSet(), settings)
        plant.tick()
    return [index for _, index in made]


class TestEnvironment(unittest.TestCase):
    def test_gymnasium_finds_nothing_wrong_with_it(self):
        for name, config in PLANTS.items():
            with self.subTest(plant=name), warnings.catch_warnings():
                warnings.simplefilter("error")
                check_env(GroupEnv(config, range(2), ticks=20), skip_render_check=True)

    def test_the_groups_add_up_to_the_whole_plant(self):
        for name, config in PLANTS.items():
            with self.subTest(plant=name):
                whole = OrderSet(config, 7, 40)
                hand_set = whole.run(HandSet())
                state = run_planner(EmulatedPlant(config, seed=7), HandSet(), 40)
                self.assertEqual(hand_set.profit, round(state.cash - config.starting_cash, 2))

                usual = gained = 0.0
                for group in group_configs(config):
                    orders = OrderSet(group, 7, 40)
                    usual += orders.benchmark.profit
                    gained += orders.benchmark.worth[-1] - orders.benchmark.worth[0]
                    gained += group.running_cost_per_tick * self.rewards(
                        orders, mean_margin(config)
                    )
                # Each plant rounds its cash to the cent, several times a tick.
                self.assertAlmostEqual(usual, whole.benchmark.profit, delta=1)
                self.assertAlmostEqual(gained, hand_set.worth[-1] - hand_set.worth[0], delta=1)

    def rewards(self, orders, margin):
        """The rewards of an episode in which the first job is always chosen, as `hand_set`."""
        play = episode(orders, margin, locked=False)
        step = next(play)
        total = step.reward
        while not step.over:
            step = play.send(0)
            total += step.reward
        return total

    def test_an_episode_can_be_repeated_and_ends_with_a_choice_that_is_still_open(self):
        env = GroupEnv(PLANTS["small"], range(2), ticks=20)
        plays = []
        for _ in range(2):
            observations, over = [env.reset(seed=5)[0]], False
            while not over:
                last = np.flatnonzero(env.action_masks())[-1]
                observation, _, terminated, over, _ = env.step(last)
                self.assertFalse(terminated)
                observations.append(observation)
            plays.append(np.array(observations))
        np.testing.assert_array_equal(*plays)
        self.assertTrue(env.action_masks().any())
        self.assertFalse(np.array_equal(plays[0][-1], plays[0][-2]))

    def test_the_episodes_go_round_the_groups_and_the_person_locks_jobs_in_half_of_them(self):
        for config in PLANTS.values():
            for sets in (2, 3):  # after twice round: each group and order set, with and without
                env, episodes = GroupEnv(config, range(sets)), 2 * sets * len(config.groups)
                picked = [env._pick(number) for number in range(episodes)]
                kinds = {(orders.config.name, orders.seed, locked) for orders, locked in picked}
                self.assertEqual(len(kinds), episodes)

    def test_the_scripted_person_can_change_what_a_control_loop_runs(self):
        config = PLANTS["small"]
        loop = ControlLoop(EmulatedPlant(config, 0), HandSet(), PlannerSettings.default(config))
        moves = 0
        for _ in range(60):
            asked = [
                asked_move(loop.plant.snapshot(), config, loop.settings.locks, 0) for _ in "ab"
            ]
            self.assertEqual(*asked)
            if asked[0] is not None:
                moves += loop.change(asked[0]).ok
                self.assertEqual(loop.settings.locks[-1].job, asked[0].args["job"])
            loop.step()
        self.assertAlmostEqual(moves / 60, CHANCE, delta=0.15)


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """A short training on the small plant, by the command, with two processes."""
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.config, cls.folder = PLANTS["small"], Path(tmp.name)
        options = [f"--{name.replace('_', '-')}={value}" for name, value in SHORT.items()]
        cls.path, printed = cls.folder / "small.zip", io.StringIO()
        with contextlib.redirect_stdout(printed):
            training([*options, "--starts=1", "--processes=2", f"--out={cls.path}"])
        cls.printed = printed.getvalue()

    def test_it_writes_a_policy_that_plans_and_is_never_refused(self):
        self.assertTrue(has_policy(self.config, self.folder))
        planner = RLPlanner.trained(self.config, self.folder)
        plant, settings = EmulatedPlant(self.config, 1), PlannerSettings.default(self.config)
        moves = 0
        for _ in range(20):
            state, forecast = plant.snapshot(), plant.forecast()
            plans = [planner.plan(state, forecast, settings, self.config) for _ in "ab"]
            self.assertEqual(*plans)
            planned = plan_and_apply(plant, planner, settings)
            self.assertTrue(all(entry["ok"] for entry in planned.entries))
            moves += sum(action.kind == "move_job" for action in planned.plan.actions)
            plant.tick()
        self.assertGreater(moves, 0)

    def test_it_prints_each_trial_and_keeps_the_facts_with_the_policy(self):
        facts = json.loads(self.path.with_suffix(".json").read_text())
        trials = facts["trials"]["seed 0"]
        self.assertEqual([trial["steps"] for trial in trials], [0, 128, 256])
        best = max(trials[1:], key=lambda trial: trial["mean_profit"])
        self.assertEqual(facts["steps"], best["steps"])
        self.assertEqual(facts["choosing"]["mean_profit"], best["mean_profit"])
        self.assertEqual(facts["settings"], vars(Settings(**SHORT, starts=1, processes=2)))
        self.assertIn("--config configs/small.toml --steps 256 ", facts["command"])
        self.assertNotIn("--out", facts["command"])
        self.assertEqual(self.printed.count("against family_batch, better on"), 4)

    def test_its_file_is_small_has_no_trace_of_this_machine_and_is_stable_baselines3_s(self):
        self.assertLess(self.path.stat().st_size, 200_000)
        with zipfile.ZipFile(self.path) as file:
            content = [file.read(name) for name in file.namelist()]
            data = json.loads(file.read("data"))
        content += [
            base64.b64decode(value[":serialized:"])
            for value in data.values()
            if isinstance(value, dict) and ":serialized:" in value
        ]
        content.append(self.path.with_suffix(".json").read_bytes())
        for trace in (str(Path.home()), str(ROOT), f"/{Path.home().name}/", "site-packages"):
            self.assertNotIn(trace.encode(), b"\n".join(content))

        policy = MaskablePPO.load(self.path, device="cpu").policy
        self.assertEqual(policy.optimizer.state_dict()["state"], {})
        ours = RLPlanner.trained(self.config, self.folder)
        self.assertEqual(answers(RLPlanner(policy), self.config), answers(ours, self.config))

    def test_an_untrained_policy_is_never_kept_however_well_it_does(self):
        trials = _Trials(every=10, say=lambda _: None)
        profits = {0: 900.0, 10: 100.0, 20: 300.0, 30: 200.0}
        for steps, profit in profits.items():
            trials.model = SimpleNamespace(
                num_timesteps=steps,
                policy=untrained(steps)._policy,
                get_env=lambda profit=profit: SimpleNamespace(
                    env_method=lambda *_, profit=profit: [[(profit, 50.0)]]
                ),
            )
            trials.on_rollout_start()
        self.assertEqual([trial.profit for trial in trials.done], list(profits.values()))
        self.assertEqual((trials.best.steps, trials.best.profit), (20, 300.0))

    def test_the_same_training_gives_the_same_policy(self):
        settings = Settings(**SHORT, starts=2, processes=1)
        trainings = [train(self.config, settings, lambda _: None) for _ in "ab"]
        self.assertEqual(*([start.trials for start in starts] for starts in trainings))
        first, again = (starts[0].weights for starts in trainings)
        for name, weights in first.items():
            np.testing.assert_array_equal(weights, again[name])
        self.assertEqual({start.seed for start in trainings[0]}, {0, 1})
        self.assertGreaterEqual(trainings[0][0].best.profit, trainings[0][1].best.profit)

    def test_a_policy_that_is_missing_or_saw_other_features_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no policy 'none' .* digital_factory.training"):
            RLPlanner.trained(replace(self.config, name="none"), self.folder)
        elsewhere = replace(self.config, name="../small")
        self.assertTrue(has_policy(elsewhere, self.folder))  # it never leaves the folder

        other = self.folder / "other.zip"
        other.write_bytes(self.path.read_bytes())
        with self.assertRaisesRegex(ValueError, "other.json, which says what it was trained on"):
            load_policy(other)
        facts = json.loads(self.path.with_suffix(".json").read_text())
        for key in ("features", "shared_features"):
            changed = facts | {key: facts[key][::-1]}
            other.with_suffix(".json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, rf"other inputs .* \({key} in other.json\)"):
                load_policy(other)

    def test_the_harness_refuses_it_for_a_plant_without_a_policy(self):
        config = self.folder / "none.toml"
        config.write_text(f'extends = "{ROOT / "configs" / "small.toml"}"\nname = "none"\n')
        self.assertFalse(has_policy(load(config)))
        printed = io.StringIO()
        with self.assertRaises(SystemExit) as end, contextlib.redirect_stderr(printed):
            runs = str(self.folder / "runs")
            evaluation(["run", "--who", "rl", "--config", str(config), "--runs-dir", runs])
        self.assertEqual(end.exception.code, 2)
        self.assertIn("no policy 'none' for the RL planner", printed.getvalue())
        self.assertFalse(Path(runs).exists())


class TestPublishedPolicies(unittest.TestCase):
    def test_every_policy_in_the_repository_was_trained(self):
        policies = sorted(MODELS.glob("*.zip"))
        self.assertTrue(policies)
        for path in policies:
            with self.subTest(policy=path.name):
                load_policy(path)  # it fits the code, and its facts are beside it
                facts = json.loads(path.with_suffix(".json").read_text())
                self.assertGreater(facts["steps"], 0)
                trials = {t["steps"]: t for t in facts["trials"][f"seed {facts['seed']}"]}
                kept = trials[facts["steps"]]
                self.assertEqual(kept["mean_profit"], facts["choosing"]["mean_profit"])


class TestPlanner(PlantTest):
    def test_the_rl_planner_isn_t_a_dispatch_planner_and_no_other_needs_pytorch(self):
        self.assertIn("rl", PLANNER_NAMES)
        self.assertNotIn("rl", DISPATCH_PLANNERS)
        code = (
            "import sys\n"
            "import digital_factory.evaluation.__main__\n"
            "from digital_factory.ui import cli\n"
            "from digital_factory.plant.config import DEFAULT_CONFIG_PATH, load\n"
            "from digital_factory.policies import loop, policy_files, registry\n"
            "config = load(DEFAULT_CONFIG_PATH)\n"
            "for name in registry.PLANNER_NAMES:\n"
            "    name == 'rl' or registry.make_planner(name, config)\n"
            "policy_files.has_policy(config)\n"
            "cli.main(['--planner', 'hand_set', '--autopilot', '1'])\n"
            "print(sorted({'torch', 'stable_baselines3', 'sb3_contrib', 'gymnasium'}"
            " & set(sys.modules)))\n"
        )
        env = {**os.environ, "PYTHONPATH": str(ROOT), "HOME": str(self.folder)}
        done = subprocess.run(
            [sys.executable, "-c", code], cwd=self.folder, env=env,
            input="exit\n", capture_output=True, text=True, check=True,
        )  # fmt: skip
        self.assertEqual(done.stdout.splitlines()[-1], "You: []")

    def test_it_explains_a_choice_with_the_network_s_preference_and_the_facts(self):
        rows = [("F001-001", 20), ("F003-001", 12), ("F001-002", 25)]
        rows = [(0, sku, 5, due, 30) for sku, due in rows]
        plant = self.plant(rows, 5000.0, one_machine_for_two_families)
        planner, settings = untrained(), PlannerSettings.default(plant.config)
        plan_and_apply(plant, planner, settings)
        state, forecast = plant.snapshot(), plant.forecast()

        def explain(job):
            return planner.explain(state, forecast, settings, plant.config, job)

        chosen, passed_over = (explain(job.id) for job in state.jobs[:2])
        first, second = (job.id for job in state.jobs[:2])
        self.assertRegex(
            chosen,
            rf"^rl chose {first} for M01, out of 3 jobs\. Its network gave {first} \d+% of its "
            r"preference; its reasons can't be read out of a network\. ",
        )
        self.assertRegex(
            passed_over,
            rf"^rl put {first} ahead of {second} on M01: its network gave {first} \d+% of its "
            rf"preference and {second} \d+%\. {first} .*; {second} .*\. These are facts the "
            "network saw, not its reasons, which can't be read out of a network",
        )

    def test_its_preferences_add_up_and_the_highest_is_chosen(self):
        config, planner = PLANTS["large"], untrained(1)
        plant, settings = EmulatedPlant(config, 0), PlannerSettings.default(config)
        planning = choices(plant.snapshot(), plant.forecast(), settings, config)
        for choice, index in decide(planning, planner.choose)[1]:
            shares = planner.preferences(choice)
            self.assertEqual(len(shares), len(choice.jobs))
            self.assertAlmostEqual(float(shares.sum()), 1, places=5)
            self.assertEqual(index, int(shares.argmax()))


if __name__ == "__main__":
    unittest.main()
