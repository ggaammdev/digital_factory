"""The emulated plant as a Gymnasium environment, in which a policy for the RL planner is trained.

A step is one choice (`policies/sequence.py`): a machine is free, and the action
is the index of the job it makes next. Everything else in a tick is planned as
the RL planner plans it.

An episode is `ticks` ticks of one machine group, run as a plant of its own
(`group_configs`): judged by the profit of a whole large plant, a single choice
drowns in the noise. No family is made in two groups and each family's orders
are drawn on their own, so the groups add up to the whole plant, as long as none
runs out of cash. The episodes go round the groups, and then on to the next of
the environment's order sets, which are seeds of the plant. In every second
episode a scripted person locks jobs (`training/person.py`).

The reward is what the plant's worth (`worth`) gained since the choice before,
less what it gained in the same ticks with `BENCHMARK` on the same orders and no
person, over the group's running cost per tick. The benchmark takes out the luck
of the orders, and doesn't change which choices are better.

An episode ends as truncated, never as terminated: the plant would go on, so
nothing is gained by running it down. The last observation is that of the first
choice after the end, from which the training estimates what was still to come.

The environments also try a policy on the whole plant, side by side, while the
training waits (`GroupEnv.trial`).
"""

from collections.abc import Generator, Mapping, Sequence
from dataclasses import replace
from functools import cached_property
from itertools import chain
from typing import Any, NamedTuple

import gymnasium as gym
import numpy as np

from digital_factory.plant.config import OrdersConfig, PlantConfig
from digital_factory.plant.emulated import EmulatedPlant
from digital_factory.plant.interface import Snapshot
from digital_factory.plant.orders import SyntheticOrders
from digital_factory.policies.base import Forecast, Plan, Planner, PlannerSettings
from digital_factory.policies.locks import Lock, add_lock, refresh
from digital_factory.policies.planners import stock_demand
from digital_factory.policies.registry import make_planner
from digital_factory.policies.rl import RLPlanner
from digital_factory.policies.rl_network import action_space, observation_space, policy_of
from digital_factory.policies.sequence import Choice, choices, mean_margin
from digital_factory.training.person import asked_move

BENCHMARK = "family_batch"  # the planner a policy is measured against
TICKS = 100  # of an episode, and of a trial


def group_configs(config: PlantConfig) -> list[PlantConfig]:
    """Each machine group that makes something as a plant of its own: its families, its machines
    and, by its share of the machines, its part of the running cost and the starting cash."""
    plants = []
    for group in config.groups:
        families = tuple(family for family in config.families if family.group == group.name)
        machines = config.machines_of(group.name)
        share = len(machines) / len(config.machines)
        if families:
            plants.append(
                replace(
                    config,
                    name=f"{config.name}-{group.name}",
                    groups=(group,),
                    families=families,
                    machines=machines,
                    running_cost_per_tick=config.running_cost_per_tick * share,
                    starting_cash=config.starting_cash * share,
                )
            )
    return plants


def worth(state: Snapshot, config: PlantConfig) -> float:
    """What the plant has, in $: its cash, and its stock and running jobs at the cost of their
    materials, so that paying for materials or stocking a product is no loss in itself."""
    stock = sum(units * config.family_of(sku).unit_cost for sku, units in state.stock.items())
    running = sum(
        job.qty * config.family(job.family).unit_cost
        for job in state.jobs
        if job.state == "running"
    )
    return state.cash + stock + running


class Course(NamedTuple):
    """How a planner did on an order set."""

    worth: list[float]  # at the start, and after each tick
    profit: float


class OrderSet:
    """A plant with the orders of one seed, and what is the same in every run on them, worked out
    once: the forecasts, which take longer than the planning, and how `BENCHMARK` does.

    The orders are drawn from the families' numbers, for a plant that replays an order history
    too: there are many sets of them, and they never end.
    """

    def __init__(self, config: PlantConfig, seed: int, ticks: int) -> None:
        self.config = replace(config, orders=OrdersConfig("synthetic"))
        self.seed = seed
        self.ticks = ticks
        self.settings = PlannerSettings.default(config)
        self._forecasts: dict[int, Forecast] = {}
        stock = tuple(family for family in config.families if family.kind == "stock")
        self._stock_orders = SyntheticOrders(replace(config, families=stock), seed)

    def plant(self) -> EmulatedPlant:
        """The plant at its start."""
        return EmulatedPlant(self.config, self.seed)

    def forecast(self, now: int) -> Forecast:
        """The plant's forecast at the tick `now`, cut down to what the planners use of it: the
        expected units per tick of each family made to stock, as if they were for one tick."""
        if now not in self._forecasts:
            ticks = range(now + 1, now + self.config.forecast_horizon + 1)
            units = {tick: self._stock_orders.expected(now, tick) for tick in ticks}
            self._forecasts[now] = {now + 1: stock_demand(units, self.config)}
        return self._forecasts[now]

    def run(self, planner: Planner) -> Course:
        """Let a planner run the plant alone for the set's ticks."""
        plant = self.plant()
        state = plant.snapshot()
        values = [worth(state, self.config)]
        for tick in range(self.ticks):
            plan = planner.plan(state, self.forecast(tick), self.settings, self.config)
            _carry_out(plant, plan)
            plant.tick()
            state = plant.snapshot()
            values.append(worth(state, self.config))
        return Course(values, round(plant.cash - self.config.starting_cash, 2))

    @cached_property
    def benchmark(self) -> Course:
        """How `BENCHMARK` does on it."""
        return self.run(make_planner(BENCHMARK, self.config))


class Step(NamedTuple):
    """A choice of an episode, and what happened since the one before."""

    observation: np.ndarray
    mask: np.ndarray
    reward: float
    over: bool  # the episode has ended, and this is the first choice after its end


class GroupEnv(gym.Env[np.ndarray, int]):
    """The environment (see the module's docstring).

    `order_sets` are the seeds it goes round. `reset(seed=n)` starts its episode number n, the
    same one every time, and each reset without a seed the next one. `trial_seeds` are its share
    of the seeds a policy is tried on.
    """

    def __init__(
        self,
        config: PlantConfig,
        order_sets: Sequence[int],
        trial_seeds: Sequence[int] = (),
        ticks: int = TICKS,
    ) -> None:
        self.observation_space = observation_space()
        self.action_space = action_space()
        self._margin = mean_margin(config)
        self._groups = [
            [OrderSet(group, seed, ticks) for seed in order_sets] for group in group_configs(config)
        ]
        self._trials = [OrderSet(config, seed, ticks) for seed in trial_seeds]
        self._ticks = ticks
        self._next = 0  # the number of the next episode

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start an episode: its first choice."""
        super().reset(seed=seed)
        number = self._next if seed is None else seed
        self._next = number + 1
        orders, locked = self._pick(number)
        self._play = episode(orders, self._margin, locked)
        self._step = next(self._play)
        if self._step.over:
            raise ValueError(
                f"{orders.config.name} has nothing to choose between in {self._ticks} ticks, so "
                "no policy can be trained on it."
            )
        return self._step.observation, {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Make the choice with the index `action`, and go on to the next one. An index that the
        mask rules out counts as 0; a masked policy never gives one."""
        self._step = self._play.send(int(action) if self._step.mask[action] else 0)
        return self._step.observation, self._step.reward, False, self._step.over, {}

    def action_masks(self) -> np.ndarray:
        """Which indexes are jobs in the choice at hand; `MaskablePPO` asks for it by this name."""
        return self._step.mask

    def prepare(self) -> None:
        """Work out now what is kept for each order set. Else it is done as each set first comes
        up, and with several environments the others wait for it every time."""
        for orders in chain(*self._groups, self._trials):
            _ = orders.benchmark

    def trial(self, weights: Mapping[str, np.ndarray]) -> list[tuple[float, float]]:
        """Let a policy with these weights run the whole plant on each of the trial seeds: its
        profit, and that of `BENCHMARK`. It leaves the episode as it is."""
        planner = RLPlanner(policy_of(weights))
        return [(orders.run(planner).profit, orders.benchmark.profit) for orders in self._trials]

    def _pick(self, number: int) -> tuple[OrderSet, bool]:
        """The orders of an episode, and whether the person locks jobs in it: in every second
        one, and for each group with every second order set, the others the next time round."""
        turn, group = divmod(number, len(self._groups))
        sets = self._groups[group]
        times_round, at = divmod(turn, len(sets))
        return sets[at], (group + at + times_round) % 2 == 1


def episode(orders: OrderSet, margin: float, locked: bool) -> Generator[Step, int, None]:
    """An episode: yields each choice and is sent its answer. The first one that is over ends it.

    `margin` is the whole plant's `mean_margin`, so that money counts the same in each group, and
    `locked` says whether the scripted person locks jobs. The reward is over the running cost per
    tick, or over that margin in a plant that costs nothing to run.

    It runs on past its end to the first choice there. When none comes in as many ticks again,
    as in a plant out of cash with its machines broken, the last observation is empty.
    """
    config, plant = orders.config, orders.plant()
    scale = config.running_cost_per_tick or margin
    state, locks, reward = plant.snapshot(), (), 0.0
    value = worth(state, config)
    for tick in range(2 * orders.ticks):
        if locked:
            state, locks = _visit(plant, state, locks, orders.seed)
        settings = replace(orders.settings, locks=locks)
        planning = choices(state, orders.forecast(tick), settings, config, margin)
        try:
            choice = next(planning)
            while True:
                answer = yield _step(choice, reward, over=tick >= orders.ticks)
                reward = 0.0
                choice = planning.send(answer)
        except StopIteration as end:
            plan = end.value
        _carry_out(plant, plan)
        state, locks = _work(plant, locks)
        before, value = value, worth(state, config)
        if tick < orders.ticks:
            usual = orders.benchmark.worth[tick + 1] - orders.benchmark.worth[tick]
            reward += (value - before - usual) / scale
    space, places = observation_space(), action_space().n
    yield Step(np.zeros(space.shape, space.dtype), np.zeros(places, bool), reward, over=True)


def _step(choice: Choice, reward: float, over: bool) -> Step:
    return Step(choice.observation, choice.mask, reward, over)


def _carry_out(plant: EmulatedPlant, plan: Plan) -> None:
    """Send a plan's actions to the plant. It never refuses one: a policy trained on a plant that
    did would have learned from a mistake in the planning."""
    for action in plan.actions:
        if not (result := plant.apply(action)).ok:
            raise RuntimeError(f"The plant refused a planned action: {result.message}")


def _visit(
    plant: EmulatedPlant, state: Snapshot, locks: tuple[Lock, ...], seed: int
) -> tuple[Snapshot, tuple[Lock, ...]]:
    """The scripted person's turn, before the tick is planned: the state and the locks after it."""
    move = asked_move(state, plant.config, locks, seed)
    if move is None or not plant.apply(move).ok:
        return state, locks
    state = plant.snapshot()
    return state, add_lock(locks, state, move.args["job"])


def _work(plant: EmulatedPlant, locks: tuple[Lock, ...]) -> tuple[Snapshot, tuple[Lock, ...]]:
    """Work the planned tick: the state and the locks after it."""
    planned = plant.snapshot() if locks else None
    plant.tick()
    state = plant.snapshot()
    return state, refresh(locks, planned, state) if planned else ()
