"""Training a policy for the RL planner, with PPO from Stable-Baselines3, in the emulated plant.

`train` makes one or more starts, one after the other. Each trains a new policy
for a number of steps, a step being one choice, on environments of its own
(`training/env.py`), one per process. Every `trial_every` steps and at its end,
the policy as it is runs the whole plant on the choosing seeds, which no
training meets, and the start keeps the one with the highest mean profit. The
best of all starts is the result, and `write` stores it.

The policy is tried at its beginning too, to show what the training adds. That
one is never kept: an untrained network can do well by luck, but a policy that
says it was trained must have been.

The length is counted in steps, never in time, and everything random comes from
the seeds in the settings. So the same settings give the same policy on the same
machine; another processor may round differently.
"""

import contextlib
import json
import platform
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field, fields
from functools import partial
from importlib.metadata import version
from itertools import chain
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.save_util import save_to_zip_file
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from digital_factory.plant.config import PlantConfig
from digital_factory.policies.policy_files import inputs
from digital_factory.policies.rl_network import (
    JobPolicy,
    action_space,
    observation_space,
    policy_of,
    weights_of,
)
from digital_factory.training.env import BENCHMARK, TICKS, GroupEnv

# A plant with more machines than this is trained for longer and tried on fewer seeds: each choice
# matters less there, and a run of it varies less and takes longer.
MANY_MACHINES = 10
DEFAULTS = {"steps": 400_000, "choosing_seeds": 40}
DEFAULTS_MANY_MACHINES = {"steps": 800_000, "choosing_seeds": 12}

FIRST_CHOOSING_SEED = 50_000
FIRST_ORDER_SETS = 1_000_000  # of the start with seed 0; those of seed 1 start at twice this

PACKAGES = ("stable-baselines3", "sb3-contrib", "gymnasium", "torch", "numpy")


def _setting(default: Any, meaning: str, zero: bool = False) -> Any:
    """A setting with its default, what it means, for the command's help, and whether it may be
    zero."""
    return field(default=default, metadata={"help": meaning, "zero": zero})


@dataclass(frozen=True)
class Settings:
    """How to train. `for_plant` gives the defaults for a plant: two of them depend on its size."""

    steps: int = _setting(DEFAULTS["steps"], "steps (choices) of each start")
    choosing_seeds: int = _setting(
        DEFAULTS["choosing_seeds"],
        f"plant seeds, from {FIRST_CHOOSING_SEED}, that the best policy is chosen on",
    )
    seed: int = _setting(0, "seed of the first start; each other start has the next one", zero=True)
    starts: int = _setting(2, "policies trained, of which the best is kept")
    processes: int = _setting(6, "environments, each in a process of its own")
    trial_every: int = _setting(50_000, "steps between two trials on the choosing seeds")
    ticks: int = _setting(TICKS, "ticks of an episode and of a trial")
    order_sets: int = _setting(80, "order sets each environment goes round")
    n_steps: int = _setting(512, "steps of each environment between two updates")
    batch_size: int = _setting(256, "steps in a minibatch")
    n_epochs: int = _setting(6, "times each update goes over its steps")
    learning_rate: float = _setting(1e-3, "learning rate")
    gamma: float = _setting(0.995, "discount per step")
    gae_lambda: float = _setting(0.95, "lambda of the advantage estimates")
    ent_coef: float = _setting(0.003, "weight of the entropy bonus", zero=True)

    def __post_init__(self) -> None:
        for setting in fields(self):
            value, zero = getattr(self, setting.name), setting.metadata["zero"]
            if value < 0 or (value == 0 and not zero):
                least = "zero or more" if zero else "more than zero"
                raise ValueError(f"{setting.name} must be {least}, not {value}.")

    @classmethod
    def for_plant(cls, config: PlantConfig, **given: float) -> "Settings":
        """The settings given, and the defaults for the config's plant."""
        many = len(config.machines) > MANY_MACHINES
        return cls(**(DEFAULTS_MANY_MACHINES if many else DEFAULTS) | given)


@dataclass(frozen=True)
class Trial:
    """How a policy did on the choosing seeds, against `BENCHMARK` on the same ones."""

    steps: int  # trained before it
    profit: float  # the mean, in $
    benchmark: float  # that of `BENCHMARK`
    better: int  # the seeds it earned more on
    seeds: int

    @property
    def gain(self) -> float | None:
        """The mean gain as a share of the benchmark's profit; None when that isn't positive."""
        return self.profit / self.benchmark - 1 if self.benchmark > 0 else None

    def __str__(self) -> str:
        more = self.profit - self.benchmark
        share = "" if self.gain is None else f" ({self.gain:+.1%})"
        return (
            f"{'-' if more < 0 else '+'}${abs(more):,.0f} a seed{share} against {BENCHMARK}, "
            f"better on {self.better} of {self.seeds}"
        )


@dataclass(frozen=True)
class Start:
    """A finished start: its trials in order, and the policy of the best one."""

    seed: int
    trials: tuple[Trial, ...]
    best: Trial
    weights: Mapping[str, np.ndarray]


def train(config: PlantConfig, settings: Settings, say: Callable[[str], None]) -> list[Start]:
    """Train a policy for the config's plant with each start, the best start first. `say` is
    told each trial's result."""
    torch.set_num_threads(1)  # the network is too small to gain from more
    starts = []
    for number in range(settings.starts):
        seed = settings.seed + number
        say(f"Start {number + 1} of {settings.starts}, seed {seed}. {BENCHMARK} goes first.")
        starts.append(_start(config, settings, seed, say))
    return sorted(starts, key=lambda start: -start.best.profit)


def _start(config: PlantConfig, settings: Settings, seed: int, say: Callable[[str], None]) -> Start:
    """One start, from an untrained policy to the best it came by."""
    trials = _Trials(settings.trial_every, say)
    with _environments(config, settings, seed) as envs:
        envs.env_method("prepare")
        model = MaskablePPO(
            JobPolicy,
            envs,
            n_steps=settings.n_steps,
            batch_size=settings.batch_size,
            n_epochs=settings.n_epochs,
            learning_rate=settings.learning_rate,
            gamma=settings.gamma,
            gae_lambda=settings.gae_lambda,
            ent_coef=settings.ent_coef,
            seed=seed,
            device="cpu",
        )
        model.set_logger(Logger(folder=None, output_formats=[]))  # it would make a folder
        model.learn(settings.steps, callback=trials)
    return Start(seed, tuple(trials.done), trials.best, trials.weights)


@contextlib.contextmanager
def _environments(config: PlantConfig, settings: Settings, seed: int) -> Iterator[VecEnv]:
    """The environments of a start, each with its own order sets and its share of the choosing
    seeds. One alone needs no process of its own."""
    first = FIRST_ORDER_SETS * (seed + 1)
    choosing = range(FIRST_CHOOSING_SEED, FIRST_CHOOSING_SEED + settings.choosing_seeds)
    makers = [
        partial(
            GroupEnv,
            config,
            range(first + settings.order_sets * n, first + settings.order_sets * (n + 1)),
            choosing[n :: settings.processes],
            settings.ticks,
        )
        for n in range(settings.processes)
    ]
    envs = SubprocVecEnv(makers, start_method="spawn") if len(makers) > 1 else DummyVecEnv(makers)
    try:
        yield envs
    finally:
        with contextlib.suppress(EOFError, OSError):  # Ctrl+C ends the processes first
            envs.close()


class _Trials(BaseCallback):
    """Tries the policy at the beginning, every so many steps and at the end, between two
    rollouts, when the environments are idle, and keeps the best of those that were trained."""

    best: Trial | None = None
    weights: dict[str, np.ndarray]

    def __init__(self, every: int, say: Callable[[str], None]) -> None:
        super().__init__()
        self.done: list[Trial] = []
        self._every = every
        self._say = say
        self._began = time.perf_counter()

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if not self.done or self._steps // self._every > self.done[-1].steps // self._every:
            self._try()

    def _on_training_end(self) -> None:
        if self._steps > self.done[-1].steps:
            self._try()

    @property
    def _steps(self) -> int:
        return self.model.num_timesteps

    def _try(self) -> None:
        began = time.perf_counter()
        weights = weights_of(self.model.policy)
        profits = list(chain(*self.training_env.env_method("trial", weights)))
        trial = Trial(
            steps=self._steps,
            profit=fmean(profit for profit, _ in profits),
            benchmark=fmean(benchmark for _, benchmark in profits),
            better=sum(profit > benchmark for profit, benchmark in profits),
            seeds=len(profits),
        )
        if trial.steps and (self.best is None or trial.profit > self.best.profit):
            self.best, self.weights = trial, weights
        self.done.append(trial)
        now = time.perf_counter()
        self._say(
            f"  {trial.steps:>9,} steps, {now - self._began:4.0f} s (this trial "
            f"{now - began:.1f} s): {trial}"
        )


def write(
    path: Path, config: PlantConfig, settings: Settings, starts: list[Start], command: str
) -> None:
    """Store the policy of the first of `starts`, the best, at `path` (a .zip), and the facts
    about it beside it. `command` is the one that trained it."""
    _save(path, settings, policy_of(starts[0].weights))
    facts = _facts(config, settings, starts) | {"command": command}
    path.with_suffix(".json").write_text(json.dumps(facts, indent=2) + "\n")


def _save(path: Path, settings: Settings, policy: JobPolicy) -> None:
    """Write the policy's weights in Stable-Baselines3's format, which `MaskablePPO.load` reads.

    `MaskablePPO.save` would add the state of the optimizer and of the last rollout, and code
    with the paths of this machine: only what it takes to load the policy goes in here.
    """
    data = {
        "policy_class": JobPolicy,
        "observation_space": observation_space(),
        "action_space": action_space(),
        "policy_kwargs": {},
        "verbose": 0,
        "n_envs": 1,
        "n_steps": settings.n_steps,
        "batch_size": settings.batch_size,
        "n_epochs": settings.n_epochs,
        "learning_rate": settings.learning_rate,
        "gamma": settings.gamma,
        "gae_lambda": settings.gae_lambda,
        "ent_coef": settings.ent_coef,
    }
    # Loading asks for the optimizer: a new one's, without a state.
    parameters = {
        "policy": policy.state_dict(),
        "policy.optimizer": policy.optimizer.state_dict(),
    }
    save_to_zip_file(path, data=data, params=parameters)


def _facts(config: PlantConfig, settings: Settings, starts: list[Start]) -> dict[str, Any]:
    """What a reader of the policy file may want to know, and what the planner checks."""
    best = starts[0]
    last = FIRST_CHOOSING_SEED + settings.choosing_seeds - 1
    return {
        "plant": config.name,
        **inputs(),
        "seed": best.seed,
        "steps": best.best.steps,
        "choosing": {
            "seeds": f"{FIRST_CHOOSING_SEED}-{last}",
            "ticks": settings.ticks,
            "benchmark": BENCHMARK,
            "benchmark_mean_profit": round(best.best.benchmark, 2),
            **_figures(best.best),
        },
        "settings": asdict(settings),
        "trials": {
            f"seed {start.seed}": [
                {"steps": trial.steps, **_figures(trial)} for trial in start.trials
            ]
            for start in sorted(starts, key=lambda start: start.seed)
        },
        "versions": {"python": platform.python_version()}
        | {package: version(package) for package in PACKAGES},
    }


def _figures(trial: Trial) -> dict[str, Any]:
    """A trial's results, for the facts."""
    return {
        "mean_profit": round(trial.profit, 2),
        "gain_pct": None if trial.gain is None else round(100 * trial.gain, 2),
        "better_on": trial.better,
    }
