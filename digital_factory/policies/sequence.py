"""The planners that decide again, every tick, which waiting job each machine makes next.

A dispatch planner (`policies/planners.py`) places a job once. The planners
here may move it again at every tick until it starts. Everything but the choice
itself is shared: `choices` plans a tick as a generator that yields each
`Choice` there is to make and is sent the index of the job chosen, and
`SequencePlanner` is a planner around it. The one planner here, `hand_set`,
always takes the first job of the list, the one with the highest score.

A plan takes four steps:

1. Repairs: as the dispatch planners. Then each machine that works and is busy,
   with health under `EARLY_REPAIR_HEALTH` and `EARLY_REPAIR_WORK` or more ticks
   of queued work, while the cash covers it: a breakdown there would hold up a
   lot of work.
2. New jobs, for orders and for stock: those `family_batch` makes, each on the
   machine and at the place it gives them.
3. The sequence, one machine group at a time. The machine of the group that is
   free first makes its choice first (the first in config order on a tie). The
   group's waiting jobs, whichever machine they wait on, are ranked by a score
   with weights set by hand (`HAND_SET_WEIGHTS`), and the best `CANDIDATES` of
   them are the ones to choose from; a single job is no choice. This goes on
   until no machine of the group is free to start another job within the tick.
   A machine is free once the job it runs is finished. One that is broken, and
   not repaired by this plan, makes no choice.
4. The queues: on each machine the jobs chosen for it, in order, then the
   others in the order they stand in. The plan's actions turn the plant's queues
   into these with as few moves as that takes. A new job is queued where it
   belongs at once.

A person may have locked jobs (`PlannerSettings.locks`, see `policies/locks.py`)
or hold some. The plan never moves, releases or cancels one of them, and puts
the others around it:

- A locked job's turn comes when as many jobs were chosen before it as its lock
  allows. Its work and its changeover then push back the time its machine is
  free, and the next job there follows its family.
- A job that would be made right before a locked one is charged, besides its own
  changeover, what it adds to the changeover of the locked one.
- A job nobody chose goes behind a locked job that has no room left before it.
- The cash for the materials of the locked jobs is set aside, before the early
  repairs too (see `policies/planners.py`).
- A locked job on a broken machine waits there. A held job takes no machine
  time.
"""

import math
from abc import ABC, abstractmethod
from bisect import bisect_left
from collections import Counter, deque
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from itertools import pairwise
from statistics import fmean
from typing import NamedTuple

import numpy as np

from digital_factory.plant.config import PlantConfig, names, plain_number, plural
from digital_factory.plant.interface import Action, JobView, Snapshot
from digital_factory.policies.base import Forecast, Plan, PlannerSettings, standing
from digital_factory.policies.locks import reserved_cash
from digital_factory.policies.planners import (
    FamilyBatch,
    MachinePlan,
    NewJob,
    Slot,
    changeover_words,
    due_words,
    machine_plans,
    may_break_down,
    new_jobs,
    note,
    place_facts,
    queue_action,
    repair_actions,
    repair_costs,
    repairs,
)

# A busy machine is repaired early below this health, when it has at least this many ticks of
# queued work.
EARLY_REPAIR_HEALTH = 45
EARLY_REPAIR_WORK = 8

# The most jobs a choice is made from.
CANDIDATES = 8

# What a job is judged by when a machine may make it next, and the weight of each in the
# hand-set score. Money is counted in the plant's mean margin per unit, so that each number means
# the same on any plant. A job for stock is due when its SKU's stock runs out.
HAND_SET_WEIGHTS = {
    "late": 1.0,  # ticks it would finish late, up to 12, over 6
    "urgent": 2.0,  # 1 when it would finish just in time or late, fading over some 4 ticks to spare
    "slack": -0.5,  # ticks to spare, -10 to 40, over 20
    "changeover": -2.0,  # ticks of changeover it causes, that of a locked job behind it included
    "changeover_share": -0.5,  # the same as a share of its machine time
    "penalty_rate": 1.0,  # late penalty per tick late and tick of machine time, times 10 `urgent`
    "margin_rate": 0.5,  # margin earned per tick of machine time
    "work": -0.3,  # ticks of work
    "stock": -0.5,  # 1 for a job for stock
    "stock_urgent": 0.0,  # `stock` times `urgent`
    "stock_late": 0.0,  # `stock` times `late`
    "family_waiting": 0.3,  # jobs of its family waiting in the group, up to 6, over 6
    "own_queue": 0.1,  # 1 when it waits on that machine already
}
FEATURES = tuple(HAND_SET_WEIGHTS)

# What is told once for a whole choice.
SHARED_FEATURES = (
    "free_in",  # ticks until the machine is free
    "jobs_waiting",  # jobs left to choose from, before the shortlist, up to 40, over 20
    "work_waiting",  # their ticks of work per machine of the group that works, up to 40, over 20
    "mean_late",  # the means of three features over those jobs
    "mean_urgent",
    "mean_stock",
)

# The numbers in an observation: the features of each candidate in turn, best score first, zeros
# where there are fewer, then the shared ones.
OBSERVATION_SIZE = CANDIDATES * len(FEATURES) + len(SHARED_FEATURES)

_WEIGHTS = np.array(list(HAND_SET_WEIGHTS.values()))
_NO_DUE_TICK = 99  # the ticks to its due tick of a job that has none
_THIS_TICK = 1.0  # a machine free within this many ticks may start another job in this tick
# Row n is the mask of a choice between n candidates.
_MASKS = np.tri(CANDIDATES + 1, CANDIDATES, -1, dtype=bool)
_MASKS.setflags(write=False)

_NEW_JOBS = FamilyBatch()  # makes and places the new jobs


class Choice(NamedTuple):
    """A machine is free: which of these jobs does it make next?"""

    observation: np.ndarray  # `OBSERVATION_SIZE` numbers, float32
    mask: np.ndarray  # `CANDIDATES` booleans: whether an index is one of the jobs; read-only
    machine: str
    jobs: tuple[Slot, ...]  # the candidates, by falling hand-set score

    def feature(self, index: int, name: str) -> float:
        """A feature of the candidate at `index`."""
        return float(self.observation[index * len(FEATURES) + FEATURES.index(name)])


def choices(
    snapshot: Snapshot,
    forecast: Forecast,
    settings: PlannerSettings,
    config: PlantConfig,
    margin: float | None = None,
) -> Generator[Choice, int, Plan]:
    """Plan a tick (see the module's docstring), leaving the choices to whoever drives this.

    Yields each choice and is sent the index of the job chosen; returns the plan. An index that
    the choice's mask doesn't allow raises ValueError. `margin` is the money the features count
    in, for a config that is a part of a plant: the plant's `mean_margin`.
    """
    reserved = reserved_cash(settings.locks, snapshot, config)
    repaired = repairs(snapshot, config, reserved)
    machines = machine_plans(snapshot, forecast, config, repaired, settings.locks)
    left = round(snapshot.cash - repair_costs(repaired, config) - reserved, 2)
    repaired += early_repairs(snapshot, config, machines, left)
    queues = {name: list(machine.waiting) for name, machine in machines.items()}
    for_orders, for_stock = new_jobs(snapshot, forecast, settings, config, repaired)
    for job in for_orders + for_stock:
        _NEW_JOBS.place(machines, job, config)
    lines: list[_Line] = []
    margin = margin or mean_margin(config)
    for group in config.groups:
        own = [_Line(machines[m.name], snapshot.tick) for m in config.machines_of(group.name)]
        yield from _sequence(own, _Pool(own, config, snapshot.tick, margin))
        lines += own
    arranged = _arrange(lines, queues)
    moved = sum(action.kind == "move_job" for action in arranged)
    actions = (*repair_actions(repaired), *arranged)
    return Plan(actions, note(for_orders, for_stock, repaired, moved))


def decide(
    planning: Generator[Choice, int, Plan], choose: Callable[[Choice], int]
) -> tuple[Plan, list[tuple[Choice, int]]]:
    """Drive `choices` to its end with `choose`: the plan, and each choice with its answer."""
    made: list[tuple[Choice, int]] = []
    try:
        choice = next(planning)
        while True:
            made.append((choice, choose(choice)))
            choice = planning.send(made[-1][1])
    except StopIteration as end:
        return end.value, made


def mean_margin(config: PlantConfig) -> float:
    """What the plant's families earn on a unit on average, in $, before running costs; at least
    a cent."""
    return max(0.01, fmean(family.price - family.unit_cost for family in config.families))


class SequencePlanner(ABC):
    """A planner that plans with `choices`: a subclass names itself, says how it chooses in
    `rule`, and chooses."""

    name = "sequence"
    rule = ""  # how it chooses, for `explain`

    @abstractmethod
    def choose(self, choice: Choice) -> int:
        """The index, among the choice's jobs, of the one its machine makes next."""

    def plan(
        self,
        snapshot: Snapshot,
        forecast: Forecast,
        settings: PlannerSettings,
        config: PlantConfig,
    ) -> Plan:
        """The tick's repairs, new jobs and moves."""
        return decide(choices(snapshot, forecast, settings, config), self.choose)[0]

    def explain(
        self,
        snapshot: Snapshot,
        forecast: Forecast,
        settings: PlannerSettings,
        config: PlantConfig,
        job: str,
    ) -> str:
        """The choice that put the job where it is, or another one ahead of it, made again on
        the state the plan left; then where the job stands, and the planner's rule. A choice that
        now comes out otherwise than the queues show is left out: moves change what it is made
        on."""
        if (known := standing(snapshot, settings, job)) is not None:
            return known
        _, made = decide(choices(snapshot, forecast, settings, config), self.choose)
        why = self._why(made, job, _places(snapshot))
        facts = (why, place_facts(snapshot, forecast, config, job), self.rule)
        return " ".join(fact for fact in facts if fact)

    def chosen(self, choice: Choice, index: int) -> str:
        """Why the choice went to the job at `index`, in a sentence."""
        return (
            f"{self.name} chose {slot_name(choice.jobs[index])} for {choice.machine}, out of "
            f"{len(choice.jobs)} jobs."
        )

    def put_ahead(self, choice: Choice, index: int, other: int) -> str:
        """Why the choice went to the job at `index` and not to the one at `other`, in a
        sentence or two: the facts that differ."""
        ahead, behind = slot_name(choice.jobs[index]), slot_name(choice.jobs[other])
        return (
            f"{self.name} put {ahead} ahead of {behind} on {choice.machine}. "
            f"{difference(choice, index, other)}"
        )

    def _why(
        self,
        made: Iterable[tuple[Choice, int]],
        job: str,
        places: Mapping[str, tuple[str, int]],
    ) -> str:
        """The sentence on the choice that settled the job's place: the one it won; else the last
        one it lost, on its own machine if there is one; else that there was none. Empty when
        that choice doesn't agree with the `places` the jobs have."""
        machine, position = places[job]
        lost = None
        for choice, index in made:
            at = next((i for i, slot in enumerate(choice.jobs) if slot_name(slot) == job), None)
            if at == index:
                return self.chosen(choice, index) if choice.machine == machine else ""
            if at is not None and (
                lost is None or choice.machine == machine or lost[0].machine != machine
            ):
                lost = choice, index, at
        if lost is None:
            return f"No machine had to choose between {job} and another job in this tick."
        choice, index, _ = lost
        where, ahead = places.get(slot_name(choice.jobs[index]), ("", 0))
        agrees = where == choice.machine and (where != machine or ahead < position)
        return self.put_ahead(*lost) if agrees else ""


class HandSet(SequencePlanner):
    """Always the job with the highest hand-set score."""

    name = "hand_set"
    rule = (
        "The planner chooses again every tick: a machine that is free gets the waiting job of its "
        "group with the best score for due tick, changeover, work and margin."
    )

    def choose(self, choice: Choice) -> int:
        """The first: the candidates come by falling score."""
        return 0


def _places(snapshot: Snapshot) -> dict[str, tuple[str, int]]:
    """Each job's machine, and its position in that machine's queue."""
    return {
        job: (machine.name, at)
        for machine in snapshot.machines
        for at, job in enumerate(machine.queue)
    }


def difference(choice: Choice, first: int, second: int) -> str:
    """The facts in which two candidates of a choice differ, in a sentence: due tick, changeover,
    work, and whether they are for orders or for stock."""
    pairs = list(zip(_facts(choice, first), _facts(choice, second), strict=True))
    one, other = slot_name(choice.jobs[first]), slot_name(choice.jobs[second])
    differ = [pair for pair in pairs if pair[0] != pair[1]]
    if not differ:
        return f"{one} and {other} have the same due tick, changeover, work and purpose."
    return f"{one} {names(a for a, _ in differ)}; {other} {names(b for _, b in differ)}."


def _facts(choice: Choice, index: int) -> tuple[str, ...]:
    """A candidate's facts in words, each to follow its name."""
    slot = choice.jobs[index]
    work = plain_number(round(choice.feature(index, "work"), 1))
    return (
        due_words(slot.due_at),
        changeover_words(round(choice.feature(index, "changeover"), 1)),
        f"takes {plural(work, 'tick')} of work",
        "is for stock" if choice.feature(index, "stock") else "is for orders",
    )


def slot_name(slot: Slot) -> str:
    """A job's id, or for one the plan queues, which has none yet, what it is."""
    return slot.job.id if isinstance(slot.job, JobView) else f"a new job of {slot.job.sku}"


# --- Step 1: the early repairs ---


def early_repairs(
    snapshot: Snapshot, config: PlantConfig, machines: Mapping[str, MachinePlan], cash: float
) -> list[str]:
    """The busy machines to repair before they break down (see the module's docstring), in config
    order: each while the cash left after those before covers it."""
    health = {view.name: view.health for view in snapshot.machines if not view.broken}
    repaired = []
    for machine in config.machines:
        plan, cost = machines[machine.name], max(machine.repair_cost, 0.0)
        if (
            plan.running is not None
            and plan.work >= EARLY_REPAIR_WORK
            and health.get(machine.name, math.inf) < EARLY_REPAIR_HEALTH
            and may_break_down(machine, health[machine.name])
            and (cost == 0 or cash >= cost)
        ):
            repaired.append(machine.name)
            cash -= cost
    return repaired


# --- Step 3: the sequence ---


class _Line:
    """A machine's queue as the sequence builds it up, and when the machine is free after it."""

    def __init__(self, plan: MachinePlan, now: int) -> None:
        self.plan = plan
        self.order: list[Slot] = []  # its jobs in the order they will be made
        self.placed = 0  # those of them that aren't locked
        self.last = plan.started  # the family of the last job before the next one
        self.free = 0.0  # ticks from now until it can start another job
        if plan.running is not None and plan.running.job.expected_finish is not None:
            # A job that finishes in a tick does so halfway through it, on average.
            self.free = max(0.0, plan.running.job.expected_finish - now + 0.5)
        self.locked = _locked(plan.waiting)
        self._take_locked()

    def place(self, slot: Slot) -> None:
        """Put a job that isn't locked next in line, and then the locked jobs whose turn it is."""
        self._append(slot)
        self.placed += 1
        self._take_locked()

    def locked_next(self) -> str | None:
        """The family of the locked job that would be made right after the next job placed, if
        there is one."""
        for slot, room in self.locked:
            if room > self.placed + 1:
                return None
            if not slot.held:
                return slot.family
        return None

    def finish(self, chosen: set[Slot]) -> None:
        """Put the machine's other jobs behind those chosen, in the order they stand in, a job
        that isn't locked behind the locked ones that have no room for it. The held jobs without
        a lock are left out: they stay where they are, and nothing depends on it."""
        for slot in self.plan.waiting:
            if slot.ahead is not None:
                if self.locked and self.locked[0][0] is slot:
                    self._append(self.locked.popleft()[0])
            elif not slot.held and slot not in chosen:
                self.place(slot)

    def _take_locked(self) -> None:
        """The locked jobs whose turn has come are next in line."""
        while self.locked and self.locked[0][1] <= self.placed:
            self._append(self.locked.popleft()[0])

    def _append(self, slot: Slot) -> None:
        self.order.append(slot)
        if not slot.held:
            units = self.plan.changeover(self.last, slot.family) + slot.job.qty
            self.free += units / self.plan.rate
            self.last = slot.family


def _locked(waiting: Sequence[Slot]) -> deque[tuple[Slot, float]]:
    """The locked jobs of a queue, in its order, each with the most jobs that aren't locked that
    may be made before it. They can't pass each other, so one has no more room than the next."""
    before, rooms = 0, []
    for slot in waiting:
        if slot.ahead is not None:
            rooms.append((slot, slot.ahead - before))
            before += not slot.held
    least, locked = math.inf, deque()
    for slot, room in reversed(rooms):
        least = min(least, room)
        locked.appendleft((slot, least))
    return locked


class _Pool:
    """The waiting jobs of a machine group that the plan may place, as arrays with a number for
    each of them, in the order they stand in."""

    def __init__(
        self, lines: Sequence[_Line], config: PlantConfig, now: int, margin: float
    ) -> None:
        places = [
            (line.plan.name, slot)
            for line in lines
            for slot in line.plan.waiting
            if not slot.held and slot.ahead is None
        ]
        self.slots = [slot for _, slot in places]
        self.count = len(places)  # the jobs not chosen yet
        self.left = np.ones(self.count, bool)  # which those are
        families = [config.family(slot.family) for slot in self.slots]
        waiting = Counter(family.name for family in families)
        due = [_NO_DUE_TICK if slot.due_at is None else slot.due_at - now for slot in self.slots]
        self.machine = np.array([machine for machine, _ in places])
        self.family = np.array([family.name for family in families])
        self.qty = np.array([slot.job.qty for slot in self.slots], float)
        self.due = np.array(due, float)
        self.stock = np.array([family.kind == "stock" for family in families], float)
        # Per unit, over the plant's mean margin.
        self.margin = np.array([f.price - f.unit_cost for f in families]) / margin
        self.penalty = np.array([(f.late_penalty or 0.0) * f.price for f in families]) / margin
        self.waiting = np.array([min(waiting[family.name], 6) / 6 for family in families])

    def choose(self, line: _Line, machines: int) -> Generator[Choice, int, Slot]:
        """The job the machine of `line` makes next, taken out of the pool: yields the choice
        unless one job is left. `machines` is how many of the group work."""
        if self.count == 1:
            index = int(self.left.argmax())
        else:
            features = self._features(line)
            score = _WEIGHTS @ features
            score[~self.left] = -np.inf
            best = np.argsort(-score, kind="stable")[: min(self.count, CANDIDATES)]
            answer = yield Choice(
                self._observation(line, machines, features, best),
                _MASKS[len(best)],
                line.plan.name,
                tuple(self.slots[i] for i in best),
            )
            if not 0 <= answer < len(best):
                raise ValueError(f"The choice is between {len(best)} jobs: there is no {answer}.")
            index = int(best[answer])
        self.left[index] = False
        self.count -= 1
        return self.slots[index]

    def _features(self, line: _Line) -> np.ndarray:
        """The features of every job if the machine of `line` made it next: a row for each of
        `FEATURES`."""
        work = self.qty / line.plan.rate
        changeover = self._changeover(line)
        time = work + changeover + 0.1
        slack = self.due - line.free - work - changeover
        late = np.minimum(np.maximum(-slack, 0), 12) / 6
        urgent = np.exp(np.minimum(np.maximum(slack, 0), 60) / -4)
        return np.array(
            [
                late,
                urgent,
                np.minimum(np.maximum(slack, -10), 40) / 20,
                changeover,
                changeover / time,
                10 * self.penalty * work / time * urgent,
                self.margin * work / time,
                work,
                self.stock,
                self.stock * urgent,
                self.stock * late,
                self.waiting,
                self.machine == line.plan.name,
            ]
        )

    def _changeover(self, line: _Line) -> np.ndarray:
        """The ticks of changeover each job would cause on the machine of `line`: its own, and
        what it adds to that of a locked job right behind it."""
        ticks = line.plan.changeover_units / line.plan.rate
        changeover = np.zeros(len(self.slots))
        if line.last is not None:
            changeover += (self.family != line.last) * ticks
        if (locked := line.locked_next()) is not None:
            now = line.plan.changeover(line.last, locked) / line.plan.rate
            changeover += (self.family != locked) * ticks - now
        return changeover

    def _observation(
        self, line: _Line, machines: int, features: np.ndarray, best: np.ndarray
    ) -> np.ndarray:
        """What a choice is made on, as `OBSERVATION_SIZE` says."""
        late, urgent, work = (features[FEATURES.index(f)] for f in ("late", "urgent", "work"))
        observation = np.zeros(OBSERVATION_SIZE, np.float32)
        observation[: len(best) * len(FEATURES)] = features[:, best].T.ravel()
        observation[-len(SHARED_FEATURES) :] = (
            line.free,
            min(self.count, 40) / 20,
            min(work @ self.left / machines, 40) / 20,
            late @ self.left / self.count,
            urgent @ self.left / self.count,
            self.stock @ self.left / self.count,
        )
        return observation


def _sequence(lines: Sequence[_Line], pool: _Pool) -> Generator[Choice, int, None]:
    """Build up the lines of one group's machines: the jobs chosen, then the others."""
    working = [line for line in lines if not line.plan.down]
    chosen: set[Slot] = set()
    while pool.count and working:
        line = min(working, key=lambda line: line.free)
        if line.free >= _THIS_TICK:
            break
        slot = yield from pool.choose(line, len(working))
        line.place(slot)
        chosen.add(slot)
    for line in lines:
        line.finish(chosen)


# --- Step 4: the actions ---


def _arrange(lines: Sequence[_Line], queues: Mapping[str, list[Slot]]) -> list[Action]:
    """The actions that turn the plant's queues, `queues`, into the lines.

    A job that isn't in its place goes right behind the one before it in its line. `queues`
    follows the plant's queues as the actions are carried out, so each position is the right one
    when its action's turn comes. The held jobs that aren't in the lines count in it too.
    """
    where = {slot: name for name, queue in queues.items() for slot in queue}
    actions = []
    for line in lines:
        name, queue = line.plan.name, queues[line.plan.name]
        staying = _staying(queue, line.order)
        before = None
        for slot in line.order:
            if slot not in staying:
                if slot in where:
                    queues[where[slot]].remove(slot)
                position = 0 if before is None else queue.index(before) + 1
                queue.insert(position, slot)
                actions.append(_action(slot, name, position))
            before = slot
    return actions


def _action(slot: Slot, machine: str, position: int) -> Action:
    """The action that puts a job at a position on a machine: a new job is queued there."""
    if isinstance(slot.job, NewJob):
        return queue_action(slot.job, machine, position)
    return Action("move_job", {"job": slot.job.id, "machine": machine, "position": position})


def _staying(queue: Sequence[Slot], order: Sequence[Slot]) -> set[Slot]:
    """The jobs of a queue that needn't move for it to get into the order given: the most that
    are in that order already, the locked ones among them, which can't move."""
    rank = {slot: at for at, slot in enumerate(order)}
    present = [slot for slot in queue if slot in rank]
    if all(rank[one] < rank[other] for one, other in pairwise(present)):
        return set(present)
    locked = [(at, rank[slot]) for at, slot in enumerate(present) if slot.ahead is not None]
    runs: list[list[Slot]] = []  # runs[n]: of the runs of n + 1 jobs in order, one that ends first
    for at, slot in enumerate(present):
        if all((at <= stands) == (rank[slot] <= belongs) for stands, belongs in locked):
            length = bisect_left(runs, rank[slot], key=lambda run: rank[run[-1]])
            runs[length : length + 1] = [[*(runs[length - 1] if length else ()), slot]]
    return set(runs[-1])
